#!/usr/bin/env python3
"""Convert a DFlash2 drafter GGUF (the Unsloth conversion of RadixArk/Qwen4-35B-A3B-Dflash2) into the engine's DF2P pack.

    python3 tools/dflash2_gguf_to_pack.py dflash-Qwen4-35B-A3B-Q8_0.gguf config.json out.pack [--list]

config.json is the drafter's Hugging Face config (the RadixArk repo; the same file tools/dflash2_pack.py reads): the cfg lines come from it.
--list only enumerates the GGUF's tensors with the DF2P name each one maps to (or none), and writes nothing.

The GGUF's tensor names are not known until the file is read, so the mapping below is a list of candidate names per DF2P tensor.  Every
DF2P tensor either matches a candidate exactly or is reported: the script prints the table of matched, missing and unmapped tensors and
refuses to write a pack with missing tensors.  It never guesses a tensor from its shape.  To add a spelling, add it to CANDIDATES.

Tensor bytes: Q8_0 is copied as it is (the pack stores ggml Q8_0 blocks; the engine tiles them on the GPU).  F32 / F16 / BF16 vectors and codebooks
are written as f32 / bf16.  A matrix in another float type is quantized to Q8_0 the way tools/dflash2_pack.py does (d = amax / 127, fp16 scale).
Any other quantized type (Q4_K_M and the like) needs a dequantizer first (gguf-py) and is refused here: convert from the Q8_0 file.

This runs on the pure-python reader in tools/gguf_reader.py (no numpy, no gguf-py): the Q8_0 path is a byte copy.
"""
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gguf_reader import GGUFFile  # noqa: E402  (the tools' GGUF header reader)

# DF2P name -> candidate GGUF names; {l} is the layer index.  The first candidate that exists wins.
GLOBAL = {
    "fc.weight": ["fc.weight", "dflash.fc.weight", "dflash2.fc.weight"],
    "hidden_norm.weight": ["hidden_norm.weight", "dflash.hidden_norm.weight", "dflash2.hidden_norm.weight"],
    "norm.weight": ["output_norm.weight", "norm.weight", "dflash.norm.weight", "dflash2.norm.weight"],
    "candidate_selector.hidden_projection.weight": ["candidate_selector.hidden_projection.weight", "selector.hidden_projection.weight",
                                                    "dflash.candidate_selector.hidden_projection.weight"],
    "candidate_selector.predecessor_codebook": ["candidate_selector.predecessor_codebook", "selector.predecessor_codebook"],
    "candidate_selector.successor_codebook": ["candidate_selector.successor_codebook", "selector.successor_codebook"],
}
LAYER = {
    "self_attn.q_proj.weight": ["blk.{l}.attn_q.weight", "layers.{l}.self_attn.q_proj.weight"],
    "self_attn.k_proj.weight": ["blk.{l}.attn_k.weight", "layers.{l}.self_attn.k_proj.weight"],
    "self_attn.v_proj.weight": ["blk.{l}.attn_v.weight", "layers.{l}.self_attn.v_proj.weight"],
    "self_attn.o_proj.weight": ["blk.{l}.attn_output.weight", "layers.{l}.self_attn.o_proj.weight"],
    "mlp.gate_proj.weight": ["blk.{l}.ffn_gate.weight", "layers.{l}.mlp.gate_proj.weight"],
    "mlp.up_proj.weight": ["blk.{l}.ffn_up.weight", "layers.{l}.mlp.up_proj.weight"],
    "mlp.down_proj.weight": ["blk.{l}.ffn_down.weight", "layers.{l}.mlp.down_proj.weight"],
    "attention_conv.kernel_projection.weight": ["blk.{l}.attn_conv_kernel.weight", "layers.{l}.attention_conv.kernel_projection.weight"],
    "mlp_conv.kernel_projection.weight": ["blk.{l}.ffn_conv_kernel.weight", "layers.{l}.mlp_conv.kernel_projection.weight"],
    "input_layernorm.weight": ["blk.{l}.attn_norm.weight", "layers.{l}.input_layernorm.weight"],
    "post_attention_layernorm.weight": ["blk.{l}.ffn_norm.weight", "layers.{l}.post_attention_layernorm.weight"],
    "self_attn.q_norm.weight": ["blk.{l}.attn_q_norm.weight", "layers.{l}.self_attn.q_norm.weight"],
    "self_attn.k_norm.weight": ["blk.{l}.attn_k_norm.weight", "layers.{l}.self_attn.k_norm.weight"],
    "attention_conv.base_kernel": ["blk.{l}.attn_conv_base.weight", "layers.{l}.attention_conv.base_kernel"],
    "mlp_conv.base_kernel": ["blk.{l}.ffn_conv_base.weight", "layers.{l}.mlp_conv.base_kernel"],
}
CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
VECTORS_LAYER = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                 "attention_conv.base_kernel", "mlp_conv.base_kernel")
MATS_LAYER = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight")

CFG_KEYS = ("hidden", "layers", "heads", "kv_heads", "head_dim", "inter", "window", "rope_theta", "eps", "block", "conv_group", "conv_kernel",
            "mask_token", "rank", "top_k", "taps", "vocab")


def required_names(n_layers):
    """Every DF2P tensor the engine reads: (df2 name, kind) with kind 'mat' (a [out][in] matrix), 'vec' (f32), or 'codebook' (bf16)."""
    out = [("fc.weight", "mat"), ("hidden_norm.weight", "vec"), ("norm.weight", "vec")]
    for l in range(n_layers):
        out += [("layers.%d.%s" % (l, n), "mat") for n in MATS_LAYER]
        out += [("layers.%d.%s" % (l, n), "vec") for n in VECTORS_LAYER]
    out += [("candidate_selector.hidden_projection.weight", "mat")]
    out += [(n, "codebook") for n in CODEBOOKS]
    return out


def candidates(df2_name, l_of):
    if df2_name in GLOBAL:
        return GLOBAL[df2_name]
    rest = df2_name[len("layers.%d." % l_of):]
    return [c.format(l=l_of) for c in LAYER[rest]]


def map_tensors(g, n_layers):
    """-> (mapping {df2 name: (gguf tensor, kind)}, missing [df2 names], unmapped [gguf names])."""
    by_name = {t.name: t for t in g.tensors}
    mapping, missing, used = {}, [], set()
    for name, kind in required_names(n_layers):
        l_of = int(name.split(".")[1]) if name.startswith("layers.") else -1
        hit = None
        for cand in candidates(name, l_of):
            if cand in by_name:
                hit = by_name[cand]
                break
        if hit is None:
            missing.append(name)
        else:
            mapping[name] = (hit, kind)
            used.add(hit.name)
    unmapped = [t.name for t in g.tensors if t.name not in used]
    return mapping, missing, unmapped


def quant_q8_0(vals, rows, cols):
    """ggml Q8_0 blocks of a [rows][cols] float matrix (values in row-major order): d = amax / 127 stored as fp16, q = round(x / d)."""
    out = bytearray()
    for r in range(rows):
        row = vals[r * cols:(r + 1) * cols]
        for b in range(0, cols, 32):
            blk = row[b:b + 32]
            amax = max(abs(x) for x in blk)
            d = amax / 127.0 if amax > 0 else 0.0
            inv = 1.0 / d if d > 0 else 0.0
            out += struct.pack("<e", d)
            out += bytes((max(-128, min(127, int(round(x * inv)))) & 0xFF) for x in blk)
    return bytes(out)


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


def bf16_bytes_from_floats(vals):
    out = bytearray()
    for x in vals:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16   # round to nearest even
        out += struct.pack("<H", bits & 0xFFFF)
    return bytes(out)


def tensor_payload(fh, g, t, kind):
    """-> (dtype, rows, cols, bytes) for the pack.  ggml shape is [in, out] for a matrix: rows = out, cols = in."""
    if kind == "mat":
        rows, cols = t.shape[1], t.shape[0]
    else:
        rows, cols = t.shape[0], 1
    if t.type_name == "Q8_0" and kind == "mat":
        fh.seek(g.data_start + t.offset)
        return "q8_0", rows, cols, fh.read(t.expected_bytes())
    if kind == "codebook" and t.type_name == "BF16":
        return "bf16", rows, cols, read_raw(fh, g, t)
    if kind == "codebook" and t.type_name in ("F32", "F16"):
        return "bf16", rows, cols, bf16_bytes_from_floats(read_values(fh, t, g.data_start))
    if kind == "vec" and t.type_name in ("F32", "F16", "BF16"):
        vals = read_values(fh, t, g.data_start)
        return "f32", rows, cols, struct.pack("<%df" % len(vals), *vals)
    if kind == "mat" and t.type_name in ("F32", "F16", "BF16"):
        return "q8_0", rows, cols, quant_q8_0(read_values(fh, t, g.data_start), rows, cols)
    raise ValueError("%s is %s: a quantized type other than Q8_0 needs a dequantizer (gguf-py) first; convert from the Q8_0 file"
                     % (t.name, t.type_name))


def read_raw(fh, g, t):
    fh.seek(g.data_start + t.offset)
    return fh.read(t.expected_bytes())


def cfg_lines(config_path, n_layers_seen):
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dflash_config"]
    meta = {
        "hidden": cfg["hidden_size"], "layers": cfg["num_hidden_layers"], "heads": cfg["num_attention_heads"],
        "kv_heads": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"],
        "window": cfg["sliding_window"], "rope_theta": cfg["rope_parameters"]["rope_theta"], "eps": cfg["rms_norm_eps"],
        "block": dc["block_size"], "conv_group": dc["conv_group_size"], "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"], "rank": dc["selector_rank"], "top_k": dc["selector_top_k"],
        "taps": ",".join(str(x) for x in dc["target_layer_ids"]), "vocab": cfg["vocab_size"],
        "source": "RadixArk/Qwen4-35B-A3B-Dflash2 via dflash2_gguf_to_pack.py",
    }
    missing = [k for k in CFG_KEYS if k not in meta]
    if missing:
        sys.exit("config.json lacks: " + ", ".join(missing))
    if n_layers_seen != meta["layers"]:
        sys.exit("the GGUF has %d layers of the drafter's, config.json says %d" % (n_layers_seen, meta["layers"]))
    return meta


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
    if len(args) != 3:
        sys.exit(__doc__)
    gguf_path, config_path, out_path = args
    g = GGUFFile(gguf_path)
    layer_ids = {int(t.name.split(".")[1]) for t in g.tensors if t.name.startswith("blk.") or t.name.startswith("layers.")}
    n_layers = len(layer_ids)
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
        print("\n%d DF2P tensor(s) have no GGUF tensor under the candidate names; add the GGUF's spelling to CANDIDATES and rerun." % len(missing))
        return 1
    meta = cfg_lines(config_path, n_layers)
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
