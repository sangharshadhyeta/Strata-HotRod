"""HYBRID slot: a DS4SLOT1 state at an ALIGNED cut P0 (even) built from a native slot of the same conversation:
   tokens[:P0]; window rings and compressor groups BLANK; the four source layers' rows [:P0/ratio]: MAPPED rows (from a patched slot, i.e. the saved maps applied to the Qwen session) or NATIVE rows;
   index keys native; no checkpoints.  The engine takes it back when the prompt continues all P0 tokens and reads the rest (P0 .. end) natively.
   python build_hybrid.py <native_slot.bin> <mapped_slot.bin|-> <out_dir> <tail_tokens>      ('-' = native rows: the structural control)
   Layout from patch_slot.layout / ds4slot.read_slot; .meta = DS4META2 (ds4_slotmeta.hpp): magic, identity, .bin bytes, n tokens, tokens, n checkpoints, checkpoints, magic."""
import sys, os, struct, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.append("/usr/local/lib64/python3.9/site-packages")
import ds4slot
WIN, FP8, FP4, FP4P, HD = 128, 528, 288, 80, 512
META_MAGIC = 0x324154454d345344
def parse(b, nl=40):
    il = struct.unpack("<Q", b[8:16])[0]; f = ds4slot.parse_identity(b[16:16 + il].decode()); ratios = f["ratios"]; o = 16 + il
    P = struct.unpack("<Q", b[o:o + 8])[0]; tok_off = o + 8; o += 8 + 4 * P; layers = []
    for i in range(nl):
        ring = o + 8; o = ring + WIN * FP8; cn = struct.unpack("<Q", b[o:o + 8])[0]; layers.append({"ring": ring, "cn": cn, "cn_off": o}); o += 8 + cn * 8
    srcs = []
    for k in sorted(f["kv_src"]):
        R = max(1, ratios[k]); rows = struct.unpack("<Q", b[o:o + 8])[0]; o += 8; srcs.append({"layer": k, "R": R, "rows": rows, "ckv": o, "ik": o + rows * FP4}); o += rows * (FP4 + FP4P)
    return il, P, tok_off, layers, srcs, o
def build(native, mapped, out_dir, tail):
    b = open(native, "rb").read(); il, P, tok_off, layers, srcs, end_state = parse(b)
    m = open(mapped, "rb").read() if mapped != "-" else None
    if m is not None: _, Pm, _, _, srcs_m, _ = parse(m); assert Pm == P, "mapped slot has another token count"
    P0 = ((P - 1 - tail) // 2) * 2                  # even, so every ratio-2 group is complete at the cut; P-1: the last token is rewritten by the next turn
    out = bytearray(b[:16 + il]); out += struct.pack("<Q", P0); out += b[tok_off:tok_off + 4 * P0]
    for ly in layers:
        out += struct.pack("<Q", WIN * FP8) + bytes(WIN * FP8)                       # window ring: blank
        out += struct.pack("<Q", ly["cn"]) + bytes(ly["cn"] * 8)                      # compressor groups c_kv and c_score: blank
    for j, s in enumerate(srcs):
        rows = P0 // s["R"]; out += struct.pack("<Q", rows)
        ckv = (m if m is not None else b)[(srcs_m if m is not None else srcs)[j]["ckv"]:][:rows * FP4]
        out += ckv + b[s["ik"]:s["ik"] + rows * FP4P]                                  # the mapped (or native) ckv rows, native index keys
    out += struct.pack("<Q", 0)                                                         # no checkpoints
    out += b[-8:]                                                                       # the end magic
    os.makedirs(out_dir, exist_ok=True); name = os.path.basename(native); dst = f"{out_dir}/{name}"; open(dst, "wb").write(bytes(out))
    nm = open(native[:-4] + ".meta", "rb").read(); il2 = struct.unpack("<Q", nm[8:16])[0]; ident = nm[16:16 + il2]
    toks = np.frombuffer(b[tok_off:tok_off + 4 * P0], dtype="<i4")
    meta = struct.pack("<QQ", META_MAGIC, il2) + ident + struct.pack("<QQ", len(out), P0) + toks.tobytes() + struct.pack("<Q", 0) + struct.pack("<Q", META_MAGIC)
    open(dst[:-4] + ".meta", "wb").write(meta)
    return dst, P, P0
if __name__ == "__main__":
    nat, mp, od, tail = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    dst, P, P0 = build(nat, mp, od, tail); s = ds4slot.read_slot(dst, n_layers=40)       # must parse as a whole, valid slot
    print(os.path.basename(dst), f"| P {P} -> cut P0 {P0} (even {P0 % 2 == 0}) | parses ok: pos {s['pos']} checkpoints {len(s['checkpoints'])} warnings {s['warnings']}",
          "| rows per source", [x["rows"] for x in s["sources"]], "| rings all zero", all(np.all(l["win_rows"] == 0) for l in s["layers"]))
