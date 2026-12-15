"""tools/mtp_rt_any.py - the MTP draft layer's runtime dir from an MTP GGUF, for either model.

    python tools/mtp_rt_any.py --layout qfn   --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf    --out <dir>
    python tools/mtp_rt_any.py --layout qwen4 --gguf <MTP>/mtp-Qwen4-35B-A3B-Q8_0.gguf  --out <dir>

Every shape (hidden width, experts, expert width, hyper-connection streams) is read from the GGUF's own tensors; nothing is
fixed to one model.  `--layout` names the file's tensor layout:

  qfn    Qwen3.8 Flash-Next's MTP file: mtp.layers.0.* names, the routed experts in the Q2_0 pack.  The output is the same as
         tools/mtp_rt.py's (experts.bin in the canonical Q2_0 blob layout, dense.bin, dense.txt; no experts.txt).
  qwen4  Qwen4-35B-A3B's MTP sidecar: blk.40.* names (eh_proj, nextn norms and hc head, hc_attn_* / hc_ffn_* fused down+inject,
         attn_*, ffn_*_shexp), the routed experts in the file's own type (Q8_0, Q4_K, ...: any type in NATIVE_GU_TYPES /
         NATIVE_D_TYPES).  The experts are written as native blobs ([gate rows | up rows | down rows], each row in the type's own
         block geometry from gguf_reader.BLOCK_GEOMETRY; Q8_0: 3,342,336 B each for 2048 x 512, Q4_K: 1,769,472 B) with
         experts.txt naming their types and shape; the engine reads that file and runs the blobs with the trunk's native grouped
         kernel (native_expert_grouped; core/mtp.cpp, load).  When the sidecar has blk.40.indexer.* (the sparse QSA indexer),
         they go to dense.bin as self_attn.indexer.k_proj / q_proj (bf16) and q_norm / k_norm (f32), and experts.txt records
         "indexer 1". An rt dir without them attends densely.

Writes experts.bin, dense.bin, dense.txt (one line per tensor: name kind rows cols offset bytes; kind = q8_0 | bf16 | f32),
and for qwen4 experts.txt and conversions.json.  The dense tensors go to 256-byte aligned offsets.  For qwen4, token_embd and
output.weight are left out of dense.bin by default (the engine reads the target's own; ~1 GB of VRAM); --keep-embd writes them.

Dense tensors: the engine's drafter loader serves f32, bf16 and q8_0 kinds only (core/mtp.cpp, the dense.txt loop and the
"is missing (q8_0)" check).  A source tensor already in one of those types is copied (Q8_0 blocks as they are, F32, BF16); any
other type is converted (Q4_K -> Q8_0 for the 2-D projections, -> bf16 for the hc_* mixers, as before) and every conversion
is listed in conversions.json with its max abs and max relative error against the values it was made from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES   # noqa: E402  (ggml type id -> name, and name -> (block elems, bytes))

LAYOUTS = ("qfn", "qwen4")
GGML_BF16 = 30
GGML_Q8_0 = 8
# the routed experts' types the engine's grouped kernel takes, by role: src/kernels/cuda/iq_kernels.cu STRATA_GU_FMTS /
# STRATA_D_FMTS, without NVFP4 (40: its blobs carry a 16-byte scale tail) and without Q6_K (14: STRATA_Q6K_EXPERTS only)
NATIVE_GU_TYPES = frozenset({2, 3, 6, 8, 12, 13, 16, 17, 18, 21, 22, 23, 29, 42})
NATIVE_D_TYPES = frozenset({2, 3, 6, 7, 8, 12, 13, 16, 17, 18, 20, 21, 22, 23, 29, 42})
Q2_PACK_ROW = 18            # bytes per 64-weight Q2_0 block
QFN_Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
          "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
          "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}
# the sparse indexer of a sparse-attention drafter layer: blk.40.indexer.<suffix> in the sidecar (the trunk's names, minus blk.N.)
INDEXER_SUFFIXES = ("k_proj.weight", "q_proj.weight", "q_norm.weight", "k_norm.weight")


class Dense:
    """dense.bin being written: each tensor at a 256-byte aligned offset, and its dense.txt line."""

    def __init__(self, out: Path):
        self.f = open(out / "dense.bin", "wb")
        self.off = 0
        self.lines: list[str] = []

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        self.f.write(b"\0" * pad)
        self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self, out: Path) -> int:
        self.f.close()
        (out / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def q8_0_blocks(values: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref over float32 values (a multiple of 32 per row): fp16 d = amax / 127, rounding half away."""
    b = values.astype(np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q2_blob(gate_up: np.ndarray, down: np.ndarray, H: int, FF: int) -> bytes:
    """One expert in the engine's Q2_0 blob layout (include/strata/kernels/cpu/expert.hpp): gate/up rows interleaved
    (2r = gate r, 2r+1 = up r), then the down rows; the codes of every row in one plane, the fp16 scales in another.
    gate_up: (2*FF, H/64*18) Q2_0 rows (gate rows first); down: (H, FF/64*18)."""
    gub = gate_up.reshape(2 * FF, H // 64, Q2_PACK_ROW)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = down.reshape(H, FF // 64, Q2_PACK_ROW)
    return b"".join([inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()])


def convert_qfn(r, out: Path, plus_one: bool) -> None:
    tens = {t.name: t for t in r.tensors}

    def need(name: str):
        if name not in tens:
            sys.exit(f"mtp_rt_any: {name} is not in the GGUF (--layout qfn expects the Flash-Next MTP file)")
        return tens[name]

    gu = np.asarray(need("mtp.layers.0.mlp.experts.gate_up_proj").data)   # (NE, 2*FF, H/64*18)
    dn = np.asarray(need("mtp.layers.0.mlp.experts.down_proj").data)      # (NE, H, FF/64*18)
    NE, FF = gu.shape[0], gu.shape[1] // 2
    H = dn.shape[1]
    if gu.shape[2] != H // 64 * Q2_PACK_ROW or dn.shape[2] != FF // 64 * Q2_PACK_ROW:
        sys.exit(f"mtp_rt_any: the expert shapes {gu.shape} / {dn.shape} are not a Q2_0 pack of {H} x {FF}")
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(q2_blob(gu[e], dn[e], H, FF))
    dense = Dense(out)
    for name, t in tens.items():
        if "experts." in name:
            continue
        short = name[len("mtp."):] if name.startswith("mtp.") else name
        short = short[len("layers.0."):] if short.startswith("layers.0.") else short
        data = np.asarray(t.data)
        if int(t.tensor_type) == 0:                     # F32 norms: the GemmaRMSNorm weight, applied as 1 + w
            arr = data.astype(np.float32) + (1.0 if plus_one else 0.0)
            dense.add(short, "f32", 1, arr.size, arr.tobytes())
        else:                                           # BF16
            u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
            u16 = u16.reshape(data.shape[0], -1)
            rows, cols = u16.shape
            if short in QFN_Q8:
                f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                dense.add(short, "q8_0", rows, cols, q8_0_blocks(f32))
            else:
                dense.add(short, "bf16", rows, cols, u16.tobytes())
    total = dense.close(out)
    blob = 3 * (H * FF * Q2_PACK_ROW // 64)
    print(f"experts.bin {NE * blob} B (Q2_0, {NE} experts of {H} x {FF}); dense.bin {total} B -> {out}")


def expert_used(r) -> int:
    # the drafter's experts per token: the GGUF's <arch>.expert_used_count (the engine reads it from experts.txt "top_k")
    hits = [f for k, f in r.fields.items() if k.endswith(".expert_used_count")]
    if not hits:
        sys.exit("mtp_rt_any: the GGUF has no .expert_used_count: the drafter's top-k cannot be recorded")
    return int(hits[0].parts[hits[0].data[0]][0])


def type_name(type_id: int) -> str:
    return GGML_TYPES.get(int(type_id), f"type{int(type_id)}")


def native_row_bytes(type_id: int, n: int, what: str) -> int:
    """bytes of one row of n values in ggml type type_id (block geometry from gguf_reader.BLOCK_GEOMETRY)."""
    name = type_name(type_id)
    if name not in BLOCK_GEOMETRY:
        sys.exit(f"mtp_rt_any: {what} is type {name}, which has no block geometry here")
    block_elems, block_bytes = BLOCK_GEOMETRY[name]
    if n % block_elems:
        sys.exit(f"mtp_rt_any: {what} is {name} with rows of {n} values, not a multiple of its {block_elems}-value block")
    return n // block_elems * block_bytes


def convert_qwen4(r, out: Path, plus_one: bool, strip_embd: bool, prefc_plus_one: bool = False) -> None:
    import gguf   # the llama.cpp gguf-py (tools/_paths.py)
    T = {t.name: t for t in r.tensors}
    conversions: list[dict] = []   # conversions.json: every dense tensor that was converted (not copied), with its error

    def need(name: str):
        if name not in T:
            sys.exit(f"mtp_rt_any: {name} is not in the GGUF (--layout qwen4 expects the Qwen4 MTP sidecar)")
        return T[name]

    def vals(name: str) -> np.ndarray:
        t = need(name)
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def mat(name: str) -> np.ndarray:
        """the tensor as numpy [out, in] float32 (GGUF's ne0 is the input width)."""
        t = need(name)
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, int(t.shape[0]))

    def norm(name: str) -> np.ndarray:
        v = vals(name)
        return v + 1.0 if plus_one else v

    def note(src: str, dst: str, src_type: int, kind: str, orig: np.ndarray, stored: bytes) -> None:
        """a conversion (not a copy): the stored bytes decoded again and compared with the values they were made from."""
        if (kind == "q8_0" and src_type == GGML_Q8_0) or (kind == "bf16" and src_type == GGML_BF16):
            return
        o = np.asarray(orig, dtype=np.float32).reshape(-1)
        if kind == "q8_0":
            d = gguf.quants.dequantize(np.frombuffer(stored, dtype=np.uint8), gguf.GGMLQuantizationType.Q8_0).reshape(-1)
        else:
            d = (np.frombuffer(stored, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        err = np.abs(d.astype(np.float32) - o)
        amax = float(np.abs(o).max()) if o.size else 0.0
        conversions.append({"tensor": src, "dense": dst, "from": type_name(src_type), "to": kind, "elements": int(o.size),
                            "max_abs_err": float(err.max()) if o.size else 0.0,
                            "max_rel_err": float(err.max()) / amax if amax > 0 else 0.0})

    def q8_of(src: str, dst: str) -> tuple[bytes, int, int]:
        """a 2-D tensor as Q8_0: its own blocks when it is Q8_0 already, else quantized here (and listed in conversions)."""
        t = need(src)
        rows, cols = int(t.shape[1]), int(t.shape[0])
        if int(t.tensor_type) == GGML_Q8_0:
            return np.ascontiguousarray(t.data).tobytes(), rows, cols
        v = vals(src)
        raw = gguf.quants.quantize(v.reshape(rows, cols), gguf.GGMLQuantizationType.Q8_0).tobytes()
        note(src, dst, int(t.tensor_type), "q8_0", v, raw)
        return raw, rows, cols

    def bf16(values: np.ndarray, src: str | None = None, dst: str = "") -> bytes:
        """the values as bf16; with src (the GGUF tensor they come from) a conversion is listed in conversions.json."""
        raw = gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), gguf.GGMLQuantizationType.BF16).tobytes()
        if src is not None:
            note(src, dst, int(need(src).tensor_type), "bf16", values, raw)
        return raw

    def f32(values: np.ndarray) -> bytes:
        return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()

    dense = Dense(out)
    # the input branches: eh_proj [N, 2N] = fc_embedding (its first N input columns: the token half) | fc_hidden (the hidden half)
    eh = mat("blk.40.nextn.eh_proj.weight")
    N = eh.shape[0]
    if eh.shape[1] != 2 * N:
        sys.exit(f"mtp_rt_any: blk.40.nextn.eh_proj.weight is {eh.shape}, not [N, 2N]")
    q8 = gguf.GGMLQuantizationType.Q8_0
    eh_raw = int(need("blk.40.nextn.eh_proj.weight").tensor_type)
    for dst, sl in (("fc_embedding.weight", eh[:, :N]), ("fc_hidden.weight", eh[:, N:])):
        raw = gguf.quants.quantize(np.ascontiguousarray(sl, dtype=np.float32), q8).tobytes()
        note("blk.40.nextn.eh_proj.weight", dst, eh_raw, "q8_0", sl, raw)
        dense.add(dst, "q8_0", N, N, raw)
    # the pre-fc norms (enorm, hnorm) take +1.0 with --prefc-norm-plus-one, and only these two (a test variant)
    def prefc(name: str) -> np.ndarray:
        g = norm(name)
        return g + 1.0 if prefc_plus_one else g   # not "+ 0.0" when off: the default output stays byte-identical
    en = prefc("blk.40.nextn.enorm.weight")
    dense.add("pre_fc_norm_embedding.weight", "f32", 1, en.size, f32(en))
    hn = prefc("blk.40.nextn.hnorm.weight")
    dense.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))
    # the final mixer (the MTP block's hc head)
    hm, hu = mat("blk.40.nextn.hc_head_down.weight"), mat("blk.40.nextn.hc_head_up.weight")   # [hc_lr, hc_dim], [hc_dim, hc_lr]
    dense.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1],
              bf16(hm, "blk.40.nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight"))
    dense.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1],
              bf16(hu, "blk.40.nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight"))
    hc_norm = norm("blk.40.nextn.hc_head_norm.weight")
    dense.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, f32(hc_norm))

    def hc_pair(prefix: str, down_inject: str, up: str, norm_name: str) -> None:
        """the sidecar fuses the down projection and the block-inject rows in one [hc_lr + hc, hc_dim] tensor"""
        x = mat(down_inject)
        hc_dim = x.shape[1]
        hc = hc_dim // N
        lr = x.shape[0] - hc
        dense.add(prefix + ".input_mix_weight_down.weight", "bf16", lr, hc_dim,
                  bf16(x[:lr], down_inject, prefix + ".input_mix_weight_down.weight"))
        dense.add(prefix + ".block_inject_weight.weight", "bf16", hc, hc_dim,
                  bf16(x[lr:], down_inject, prefix + ".block_inject_weight.weight"))
        u = mat(up)
        dense.add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1],
                  bf16(u, up, prefix + ".input_mix_weight_up.weight"))
        g = norm(norm_name)
        dense.add(prefix + ".hc_norm.weight", "f32", 1, g.size, f32(g))

    hc_pair("attn_hyper_connection", "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight", "blk.40.hc_attn_norm.weight")
    hc_pair("mlp_hyper_connection", "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight", "blk.40.hc_ffn_norm.weight")
    # attention: the projections as Q8_0, the q/k norms as F32
    for src, dst in (("blk.40.attn_q.weight", "self_attn.q_proj.weight"), ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
                     ("blk.40.attn_v.weight", "self_attn.v_proj.weight"), ("blk.40.attn_output.weight", "self_attn.o_proj.weight")):
        raw, rows, cols = q8_of(src, dst)
        dense.add(dst, "q8_0", rows, cols, raw)
    for src, dst in (("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"), ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight")):
        g = norm(src)
        dense.add(dst, "f32", 1, g.size, f32(g))
    # the sparse indexer (a sparse-attention model's drafter layer): the trunk's blk.N.indexer.* tensors under the same names
    # (layout.cpp, layer.cpp). The projections are bf16 in the engine, the norms f32, as the trunk reads them. A file
    # without them keeps dense drafter attention; a file with only some of them is refused.
    present = [f"blk.40.indexer.{s}" in T for s in INDEXER_SUFFIXES]
    if any(present) and not all(present):
        sys.exit("mtp_rt_any: the blk.40.indexer.* tensors are only partly in the GGUF: " +
                 ", ".join(s for s, p in zip(INDEXER_SUFFIXES, present) if not p) + " missing")
    has_indexer = all(present)
    if has_indexer:
        for src, dst in (("blk.40.indexer.k_proj.weight", "self_attn.indexer.k_proj.weight"),
                         ("blk.40.indexer.q_proj.weight", "self_attn.indexer.q_proj.weight")):
            m = mat(src)                                       # [idx_key_dim | idx_q_heads * idx_key_dim, n_embd]
            dense.add(dst, "bf16", m.shape[0], m.shape[1], bf16(m, src, dst))
        for src, dst in (("blk.40.indexer.q_norm.weight", "self_attn.indexer.q_norm.weight"),
                         ("blk.40.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight")):
            g = norm(src)
            dense.add(dst, "f32", 1, g.size, f32(g))
    # the shared expert, the router (bf16: the drafter reads it through bf16) and the shared expert's gate
    for src, dst in (("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                     ("blk.40.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")):
        raw, rows, cols = q8_of(src, dst)
        dense.add(dst, "q8_0", rows, cols, raw)
    rg = mat("blk.40.ffn_gate_inp.weight")
    dense.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg, "blk.40.ffn_gate_inp.weight", "mlp.gate.weight"))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    dense.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size,
              bf16(sg, "blk.40.ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"))
    # the embedding and the head: the engine reads the target's own (token_embd, output.weight), so these are optional
    if not strip_embd:
        for src in ("token_embd.weight", "output.weight"):
            if src in T:
                raw, rows, cols = q8_of(src, src)
                dense.add(src, "q8_0", rows, cols, raw)
    total = dense.close(out)

    # the routed experts, in the file's own types: gate and up share one type (the engine's experts.txt has gu_type and d_type),
    # each expert [gate rows | up rows | down rows] as that type's blocks (gguf_reader.BLOCK_GEOMETRY; the raw bytes, no conversion)
    gt, ut, dt = need("blk.40.ffn_gate_exps.weight"), need("blk.40.ffn_up_exps.weight"), need("blk.40.ffn_down_exps.weight")
    gu_t, d_t = int(gt.tensor_type), int(dt.tensor_type)
    if int(ut.tensor_type) != gu_t:
        sys.exit(f"mtp_rt_any: the gate experts are {type_name(gu_t)} and the up experts {type_name(ut.tensor_type)}: "
                 "the engine takes one gate/up type")
    if gu_t not in NATIVE_GU_TYPES:
        sys.exit(f"mtp_rt_any: the gate/up experts are {type_name(gu_t)}: not a type the engine's grouped kernel takes for gate/up")
    if d_t not in NATIVE_D_TYPES:
        sys.exit(f"mtp_rt_any: the down experts are {type_name(d_t)}: not a type the engine's grouped kernel takes for down")
    h, ff, ne = int(gt.shape[0]), int(gt.shape[1]), int(gt.shape[2])   # GGUF's ne: input width, expert FFN width, experts
    top_k = expert_used(r)
    gu_row, d_row = native_row_bytes(gu_t, h, "the gate/up experts"), native_row_bytes(d_t, ff, "the down experts")
    # the rest of the engine's native_expert_supported (src/kernels/cuda/iq_kernels.cu): whole 256-value blocks in the expert
    if h % 256 or (ff * h) % 256:
        sys.exit(f"mtp_rt_any: the experts are {h} x {ff}: the engine's native kernel wants n_embd % 256 == 0 and (n_ff * n_embd) % 256 == 0")
    for t, n_rows, row, what in ((gt, ne * ff, gu_row, "gate"), (ut, ne * ff, gu_row, "up"), (dt, ne * h, d_row, "down")):
        if int(np.asarray(t.data).nbytes) != n_rows * row:
            sys.exit(f"mtp_rt_any: the {what} experts hold {int(np.asarray(t.data).nbytes)} B, not {n_rows} rows of {row} B")
    gb = np.ascontiguousarray(gt.data).reshape(ne, ff, gu_row)
    ub = np.ascontiguousarray(ut.data).reshape(ne, ff, gu_row)
    db = np.ascontiguousarray(dt.data).reshape(ne, h, d_row)
    blob = 2 * ff * gu_row + h * d_row
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            f.write(gb[e].tobytes())
            f.write(ub[e].tobytes())
            f.write(db[e].tobytes())
    (out / "experts.txt").write_text(
        "format native\n"
        f"gu_type {gu_t}\n"
        f"d_type {d_t}\n"
        f"n_expert {ne}\n"
        f"top_k {top_k}\n"
        f"n_embd {h}\n"
        f"n_ff {ff}\n"
        f"blob_bytes {blob}\n"
        f"indexer {int(has_indexer)}\n",   # 1: dense.txt carries self_attn.indexer.* (the drafter attends sparsely over them)
        encoding="utf-8")
    (out / "conversions.json").write_text(json.dumps(conversions, indent=1) + "\n", encoding="utf-8")
    for c in conversions:
        print(f"  converted {c['tensor']} {c['from']} -> {c['to']} ({c['dense']}): max abs err {c['max_abs_err']:.3e}, "
              f"max rel err {c['max_rel_err']:.3e}")
    print(f"experts.bin {ne * blob} B ({ne} x {blob} B, {type_name(gu_t)}/{type_name(d_t)} native); dense.bin {total} B -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the MTP GGUF")
    ap.add_argument("--out", required=True, help="the --mtp directory to write")
    ap.add_argument("--layout", required=True, choices=LAYOUTS, help="the GGUF's tensor layout (see above)")
    ap.add_argument("--norm-plus-one", choices=("yes", "no"), default=None,
                    help="add 1 to the F32 norm weights (GemmaRMSNorm). Default: yes for qfn (as tools/mtp_rt.py), no for qwen4 "
                         "(as tools/mtp_qwen4_rt.py)")
    ap.add_argument("--keep-embd", action="store_true",
                    help="qwen4: also write token_embd and output.weight into dense.bin (default: left out; the engine never reads them)")
    ap.add_argument("--prefc-norm-plus-one", action="store_true",
                    help="qwen4: add 1.0 to the pre-fc norms enorm and hnorm only (not the q/k norms or any other norm). "
                         "Default off: the GGUF gammas as they are. tools/mtp_rt_patch_prefc.py makes the same change on an existing dir")
    a = ap.parse_args()
    from _paths import add_gguf_py   # the llama.cpp gguf-py (tools/_paths.py), imported after --help
    add_gguf_py()
    import gguf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    plus_one = (a.norm_plus_one == "yes") if a.norm_plus_one is not None else (a.layout == "qfn")
    if a.layout == "qfn":
        convert_qfn(r, out, plus_one)
    else:
        convert_qwen4(r, out, plus_one, not a.keep_embd, a.prefc_norm_plus_one)
    return 0


if __name__ == "__main__":
    sys.exit(main())
