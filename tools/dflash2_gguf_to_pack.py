#!/usr/bin/env python3
"""Convert a DFlash2 drafter GGUF (the Unsloth conversion of RadixArk/Qwen4-35B-A3B-Dflash2) into the engine's DF2P pack.

    python3 tools/dflash2_gguf_to_pack.py dflash-Qwen4-35B-A3B-Q8_0.gguf out.pack [--list]

The cfg lines come from the GGUF's own metadata (the dflash.* keys and the tokenizer's mask token and vocabulary).  The taps are the
GGUF's dflash.target_layers minus 1: the converter writes them 0-based, the way the engine reads them (upstream's converter adds 1 the same way,
terminal/strata_control/drafting.py lists the Qwen4 pack's taps as 19,23,27,31,35).
--list only enumerates the GGUF's tensors with the DF2P name each one maps to (or none), and writes nothing.

Every DF2P tensor has exactly one GGUF name below (the names of the Unsloth file).  A tensor with no such name is reported and the script
refuses to write a pack; it never guesses a tensor from its shape.

Tensor bytes: a Q8_0 matrix is copied as it is (the pack stores ggml Q8_0 blocks; the engine tiles them on the GPU).  F32 vectors are written
as f32.  A Q8_0 codebook is dequantized (d * q, exact in f32) and rounded to bf16, the dtype the selector's kernel reads: that rounding is
the only precision the pack loses against the GGUF (bf16 keeps 8 mantissa bits, a Q8_0 value keeps about 8 as well, so the loss is at most
one bf16 ulp per codebook entry).  Any other quantized type is refused: convert from the Q8_0 file.

This runs on the pure-python reader in tools/gguf_reader.py (no numpy, no gguf-py).
"""
import struct
import sys

import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gguf_reader import GGUFFile  # noqa: E402  (the tools' GGUF header reader)

# DF2P name -> the GGUF tensor name (one spelling each: the Unsloth file's)
GLOBAL = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
LAYER = {
    "self_attn.q_proj.weight": "blk.{l}.attn_q.weight",
    "self_attn.k_proj.weight": "blk.{l}.attn_k.weight",
    "self_attn.v_proj.weight": "blk.{l}.attn_v.weight",
    "self_attn.o_proj.weight": "blk.{l}.attn_output.weight",
    "mlp.gate_proj.weight": "blk.{l}.ffn_gate.weight",
    "mlp.up_proj.weight": "blk.{l}.ffn_up.weight",
    "mlp.down_proj.weight": "blk.{l}.ffn_down.weight",
    "attention_conv.kernel_projection.weight": "blk.{l}.attn_conv_proj.weight",
    "mlp_conv.kernel_projection.weight": "blk.{l}.ffn_conv_proj.weight",
    "input_layernorm.weight": "blk.{l}.attn_norm.weight",
    "post_attention_layernorm.weight": "blk.{l}.ffn_norm.weight",
    "self_attn.q_norm.weight": "blk.{l}.attn_q_norm.weight",
    "self_attn.k_norm.weight": "blk.{l}.attn_k_norm.weight",
    "attention_conv.base_kernel": "blk.{l}.attn_conv_base",
    "mlp_conv.base_kernel": "blk.{l}.ffn_conv_base",
}
CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
VECTORS_LAYER = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                 "attention_conv.base_kernel", "mlp_conv.base_kernel")
MATS_LAYER = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight")


def required_names(n_layers):
    """Every DF2P tensor the engine reads: (df2 name, kind) with kind 'mat' (a [out][in] matrix), 'vec' (f32), or 'codebook' (bf16)."""
    out = [("fc.weight", "mat"), ("hidden_norm.weight", "vec"), ("norm.weight", "vec")]
    for l in range(n_layers):
        out += [("layers.%d.%s" % (l, n), "mat") for n in MATS_LAYER]
        out += [("layers.%d.%s" % (l, n), "vec") for n in VECTORS_LAYER]
    out += [("candidate_selector.hidden_projection.weight", "mat")]
    out += [(n, "codebook") for n in CODEBOOKS]
    return out


def gguf_name(df2_name):
    if df2_name in GLOBAL:
        return GLOBAL[df2_name]
    rest = df2_name.split(".", 2)[2]
    l_of = int(df2_name.split(".")[1])
    return LAYER[rest].format(l=l_of)


def map_tensors(g, n_layers):
    """-> (mapping {df2 name: (TensorInfo, kind)}, missing [df2 names], unmapped [gguf names])."""
    by_name = {t.name: t for t in g.tensors}
    mapping, missing, used = {}, [], set()
    for name, kind in required_names(n_layers):
        gn = gguf_name(name)
        if gn in by_name:
            mapping[name] = (by_name[gn], kind)
            used.add(gn)
        else:
            missing.append(name + " <- " + gn)
    unmapped = [t.name for t in g.tensors if t.name not in used]
    return mapping, missing, unmapped


def cfg_from_metadata(g):
    """The pack's cfg lines from the GGUF's metadata; the key of each one is printed beside it so a wrong key is visible."""
    md = g.metadata

    def need(key):
        if key not in md:
            sys.exit("the GGUF lacks metadata key " + key)
        return md[key]

    taps = [int(x) - 1 for x in need("dflash.target_layers")]    # GGUF ids are 1-based (see the module docstring)
    heads, kv_heads = need("dflash.attention.head_count"), need("dflash.attention.head_count_kv")
    # The block's attention is causal on the Qwen4 drafter (upstream dflash2_attention_mode: the q4_lite shape) and not on Flash-Next.  The GGUF
    # tells them apart by its shape: 16 query heads over 2 K/V heads is 8 query heads per K/V head, Flash-Next's is 4.  The engine reads this line
    # (STRATA_DF2_CAUSAL overrides it) and takes the same rule for a pack that has no line.
    causal = 1 if heads >= 8 * kv_heads else 0
    return {
        "hidden": need("dflash.embedding_length"),
        "layers": need("dflash.block_count"),
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": need("dflash.attention.key_length"),
        "inter": need("dflash.feed_forward_length"),
        "window": need("dflash.attention.sliding_window"),
        "rope_theta": need("dflash.rope.freq_base"),
        "eps": need("dflash.attention.layer_norm_rms_epsilon"),
        "block": need("dflash.block_size"),
        "causal": causal,
        "conv_group": need("dflash.conv_group_size"),
        "conv_kernel": need("dflash.conv_kernel_size"),
        "mask_token": need("tokenizer.ggml.mask_token_id"),
        "rank": need("dflash.selector_rank"),
        "top_k": need("dflash.selector_top_k"),
        "taps": ",".join(str(x) for x in taps),
        "vocab": len(need("tokenizer.ggml.tokens")),
        "source": "Unsloth GGUF of RadixArk/Qwen4-35B-A3B-Dflash2 via dflash2_gguf_to_pack.py",
    }


def read_values(fh, t, data_start):
    """A float tensor's values as a flat list of Python floats (f32, f16 or bf16 storage)."""
    n = t.elements
    fh.seek(data_start + t.offset)
    raw = fh.read(t.expected_bytes())
    if t.type_name == "F32":
        return list(struct.unpack("<%df" % n, raw))
    if t.type_name == "F16":
        return list(struct.unpack("<%de" % n, raw))
    if t.type_name == "BF16":
        ints = struct.unpack("<%dH" % n, raw)
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in ints]
    raise ValueError("not a float tensor: " + t.type_name)


def dequant_q8_0(raw):
    """ggml Q8_0 bytes -> generator of f32 values (d * q, exact in f32: fp16 d times an int8 q); streamed, a codebook is 63M values."""
    for b in range(0, len(raw), 34):
        d = struct.unpack_from("<e", raw, b)[0]
        for q in struct.unpack_from("<32b", raw, b + 2):
            yield d * q


def bf16_bytes_from_floats(vals):
    out = bytearray()
    for x in vals:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16   # round to nearest even
        out += struct.pack("<H", bits & 0xFFFF)
    return bytes(out)


def tensor_payload(fh, g, t, kind):
    """-> (dtype, rows, cols, bytes) for the pack.  ggml shape is [in, out] for a matrix: rows = out, cols = in; a codebook is
    [rank, vocab] in ggml, stored as [vocab][rank] (rows = vocab, cols = rank), the layout the selector kernel reads."""
    if kind == "mat":
        rows, cols = t.shape[1], t.shape[0]
    elif kind == "codebook":
        rows, cols = t.shape[1], t.shape[0]
    else:
        rows, cols = t.shape[0], 1
    fh.seek(g.data_start + t.offset)
    if t.type_name == "Q8_0" and kind == "mat":
        return "q8_0", rows, cols, fh.read(t.expected_bytes())
    if t.type_name == "Q8_0" and kind == "codebook":
        vals = dequant_q8_0(fh.read(t.expected_bytes()))
        return "bf16", rows, cols, bf16_bytes_from_floats(vals)
    if kind == "vec" and t.type_name in ("F32", "F16", "BF16"):
        vals = read_values(fh, t, g.data_start)
        return "f32", rows, cols, struct.pack("<%df" % len(vals), *vals)
    if kind == "codebook" and t.type_name in ("F32", "F16", "BF16"):
        return "bf16", rows, cols, bf16_bytes_from_floats(read_values(fh, t, g.data_start))
    raise ValueError("%s is %s: only Q8_0 matrices and codebooks, and float vectors, are read; convert from the Q8_0 file"
                     % (t.name, t.type_name))


def write_pack(out_path, meta, entries):
    """DF2P v1: 'DF2P', u32 1, u32 index_len, a text index padded so the data starts on a 4096 multiple, then 256-byte aligned tensors."""
    off = 0
    for e in entries:
        off = (off + 255) & ~255
        e["offset"] = off
        off += len(e["data"])
    lines = ["cfg %s %s" % (k, str(v).replace(" ", "_")) for k, v in meta.items()]
    for e in entries:
        lines.append("t %s %s %d %d %d %d" % (e["name"], e["dtype"], e["rows"], e["cols"], e["offset"], len(e["data"])))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for e in entries:
            o.seek(base + e["offset"])
            o.write(e["data"])
    return base + off


def main(argv):
    args = [a for a in argv if a != "--list"]
    list_only = "--list" in argv
    if len(args) != 2 and not list_only:
        sys.exit(__doc__)
    if list_only and len(args) != 1:
        sys.exit(__doc__)
    gguf_path = args[0]
    out_path = args[1] if len(args) == 2 else None
    g = GGUFFile(gguf_path)
    n_layers = int(g.metadata["dflash.block_count"])
    mapping, missing, unmapped = map_tensors(g, n_layers)
    print("%-62s %-8s %-18s %s" % ("DF2P tensor", "type", "shape (ggml)", "GGUF tensor"))
    for name, kind in required_names(n_layers):
        if name in mapping:
            t = mapping[name][0]
            print("%-62s %-8s %-18s %s" % (name, t.type_name, "x".join(str(d) for d in t.shape), t.name))
        else:
            print("%-62s %-8s %-18s %s" % (name, "-", "-", "MISSING"))
    print("unmapped GGUF tensors (not used by the pack): %d" % len(unmapped))
    for name in unmapped:
        print("    " + name)
    if list_only:
        return 0
    if missing:
        print("\n%d DF2P tensor(s) have no GGUF tensor under the name in the table; refusing to write:" % len(missing))
        for m in missing:
            print("    " + m)
        return 1
    meta = cfg_from_metadata(g)
    entries = []
    with open(gguf_path, "rb") as fh:
        for name, kind in required_names(n_layers):
            t = mapping[name][0]
            dtype, rows, cols, data = tensor_payload(fh, g, t, kind)
            entries.append({"name": name, "dtype": dtype, "rows": rows, "cols": cols, "data": data})
    total = write_pack(out_path, meta, entries)
    print("wrote %s: %d tensors, %.1f MB" % (out_path, len(entries), total / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
