#!/usr/bin/env python3
"""QDH phase 2, step M4: the CPU reference for the engine's extra MoE row (src/qdh/row.cpp, include/strata/qdh/row.hpp).

For host MoE inputs x (rows of width H, the host's n_embd), the host's routed part r of its MoE output and the host's row bo,
the engine's prompt hook does (METHOD-qdh-phase2.md section 1, one fixed donor expert):

    q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean              width Q  (donor n_embd)
    ye     = donor expert(q) = (silu(q @ gate.T) * (q @ up.T)) @ down.T       the expert read from donor's own pack
    y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean             width H
    bo    += g * (y - r)                    (g = 0: bo is left alone, nothing is computed)

`r` is the host's routed part: the same combine of the same routed experts with a zero shared row.  `y` alone (without
the routed part) is what --out writes when no routed part is given.

The spec is the same text file the engine reads (key value per line, '#' comments; relative paths are taken from the spec's
directory):

    host_layer 17            the host layer whose MoE output gets the row
    donor_layer 12           donor layer of the expert (its line in native_experts.txt)
    donor_expert 37          expert index in that layer
    weight 0.25              g, in [0, 1]
    donor_pack /path/dir     directory with native_experts.txt
    donor_shard_dir /path    directory with the GGUF shards the pack names (optional; default donor_pack)
    donor_n_embd N           optional CHECK only (e.g. the value the donor GGUF holds): widths come from the GGUF
    fwd_W f.npy              [H, Q] float32 (align.py: fwd_W)
    fwd_in_mean f.npy        [H]
    fwd_out_mean f.npy       [Q]
    bwd_W f.npy              [Q, H]
    bwd_in_mean f.npy        [Q]
    bwd_out_mean f.npy       [H]

Usage
  row_ref.py SPEC --x x.npy [--out y.npy]                   x is [n, H] float32 (or [H]); writes the unweighted y
  row_ref.py SPEC --x x.npy --routed r.npy --host bo.npy --out bo_new.npy
                                                            the row the engine computes: bo + g * (y - r)
  row_ref.py SPEC --random 4 --host-n-embd 2048 ...         x drawn from N(0, 1) (for quick looks)
  row_ref.py --selftest                                     a tiny F32 pack in a temp dir; needs no model files

Expected agreement with the engine: F32 experts agree to float32 rounding.  K-quant and i-quant experts go through the
engine's int8 / Q8_K activation quantisation (ggml-cpu's vec_dot), which this reference does not repeat: compare with a
relative bar.
Memory: the expert is dequantised for one call (about 2 * n_ff * n_embd * 4 bytes); the maps are small.
Reading donor's bytes for K-quant types needs gguf-py: STRATA_GGUF_PY (default: the expert_probe.py path).  F32 and F16 need nothing.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile

import numpy as np

GGUF_PY = os.environ.get("STRATA_GGUF_PY", "/home/Projects/hotrod/Strata/third_party/llama.cpp/gguf-py")
GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
PLAIN = {GGML_F32: (1, 4, "<f4"), GGML_F16: (1, 2, "<f2")}   # ggml type -> (block elems, bytes per block, numpy dtype)

KEYS_INT = ("host_layer", "donor_layer")
KEYS_CHECK = ("donor_n_embd", "donor_n_ff", "donor_n_expert")   # optional checks against the donor's GGUF
KEYS_ROUTER = ("donor_top_n", "donor_renorm", "donor_experts", "donor_resident", "donor_profile")
KEYS_PATH_REQ = ("donor_pack", "fwd_in_mean", "fwd_out_mean", "bwd_in_mean", "bwd_out_mean")
KEYS_MAP = ("fwd_W", "fwd_U", "fwd_V", "fwd_rank", "bwd_W", "bwd_U", "bwd_V", "bwd_rank")   # dense W, or U + V + rank (low rank)
KEYS_LOOP = ("loop_pass", "replace")   # baby step 27: the loop row's keys (0/1, optional)
KEYS_SUPP = ("supp_W", "supp_in_mean", "supp_out_mean", "supp_pca_mu", "supp_pca_V", "donor_state_dir")   # baby step 27's supported map
KEYS_ALL = KEYS_INT + ("donor_expert",) + KEYS_CHECK + KEYS_ROUTER + ("weight", "donor_shard_dir", "donor_native") + KEYS_PATH_REQ + KEYS_MAP + KEYS_LOOP + KEYS_SUPP


def is_absolute(p: str) -> bool:
    return p[:1] in ("/", "\\") or (len(p) > 1 and p[1] == ":")


def load_spec(path: str) -> dict:
    base = os.path.dirname(os.path.abspath(path))
    kv: dict = {}
    with open(path) as f:
        for raw in f:
            t = raw.strip()
            if not t or t.startswith("#"):
                continue
            parts = t.split(None, 1)
            key = parts[0]
            value = parts[1].strip() if len(parts) > 1 else ""
            if key not in KEYS_ALL:
                raise ValueError("unknown spec key '%s'" % key)
            if key in kv:
                raise ValueError("spec key '%s' given twice" % key)
            if not value:
                raise ValueError("spec key '%s' has no value" % key)
            kv[key] = value
    for k in KEYS_INT + ("weight",) + KEYS_PATH_REQ:
        if k not in kv:
            raise ValueError("spec has no '%s'" % k)
    for name, w, u, v, rk in (("fwd", "fwd_W", "fwd_U", "fwd_V", "fwd_rank"), ("bwd", "bwd_W", "bwd_U", "bwd_V", "bwd_rank")):
        dense = w in kv
        lr = sum(k in kv for k in (u, v, rk))
        if not ((dense and lr == 0) or ((not dense) and lr == 3)):
            raise ValueError("the %s map is %s (dense) or %s + %s + %s (low rank), one of the two" % (name, w, u, v, rk))
        if not dense and int(kv[rk]) < 1:
            raise ValueError("the %s rank must be at least 1" % name)
    s_rank = {"fwd_rank": int(kv.get("fwd_rank", "0")), "bwd_rank": int(kv.get("bwd_rank", "0"))}
    router = "donor_top_n" in kv
    if router:
        if "donor_expert" in kv:
            raise ValueError("donor_expert (fixed mode) and donor_top_n (router mode) are two modes; give one")
        has_list = "donor_experts" in kv
        has_res = "donor_resident" in kv or "donor_profile" in kv
        if has_list == has_res or (has_res and ("donor_resident" not in kv or "donor_profile" not in kv)):
            raise ValueError("router mode needs donor_experts (a list) or donor_resident M with donor_profile (not both)")
    else:
        if "donor_expert" not in kv:
            raise ValueError("spec has no 'donor_expert' (fixed mode) and no 'donor_top_n' (router mode)")
        for k in ("donor_renorm", "donor_experts", "donor_resident", "donor_profile"):
            if k in kv:
                raise ValueError("'%s' is a router-mode key; give donor_top_n too" % k)
    s = {k: int(kv[k]) for k in KEYS_INT}
    s["donor_expert"] = int(kv["donor_expert"]) if "donor_expert" in kv else -1
    s["donor_top_n"] = int(kv["donor_top_n"]) if router else 0
    s["donor_renorm"] = int(kv.get("donor_renorm", "0")) if router else 0
    if s["donor_renorm"] not in (0, 1):
        raise ValueError("donor_renorm is 0 or 1")
    s["donor_resident"] = int(kv["donor_resident"]) if "donor_resident" in kv else 0
    s["donor_experts"] = [int(t) for t in kv["donor_experts"].replace(",", " ").split()] if "donor_experts" in kv else []
    for k in KEYS_CHECK:
        s[k] = int(kv[k]) if k in kv else 0
    s["weight"] = float(kv["weight"])
    s["loop_pass"] = int(kv["loop_pass"]) if "loop_pass" in kv else 0
    s["replace"] = int(kv["replace"]) if "replace" in kv else 0
    if s["loop_pass"] not in (0, 1) or s["replace"] not in (0, 1):
        raise ValueError("loop_pass and replace are 0 or 1")
    if not np.isfinite(s["weight"]) or not (0.0 <= s["weight"] <= 1.0):
        raise ValueError("weight must be a number in [0, 1]")
    if s["host_layer"] < 0 or s["donor_layer"] < 0 or s["donor_expert"] < -1 or s["donor_top_n"] < 0 or s["donor_resident"] < 0:
        raise ValueError("the spec's layers, expert or counts are out of range")
    if router and s["donor_top_n"] < 1:
        raise ValueError("donor_top_n must be at least 1")
    if not router and s["donor_expert"] < 0:
        raise ValueError("donor_expert is out of range")

    def resolve(p: str) -> str:
        return p if is_absolute(p) else os.path.join(base, p)

    for k in KEYS_PATH_REQ + KEYS_MAP[:1] + KEYS_MAP[1:3] + KEYS_MAP[4:7] + ("donor_shard_dir", "donor_profile"):
        if k in kv and not k.endswith("rank"):
            s[k] = resolve(kv[k])
    for k in KEYS_SUPP:   # baby step 27's supported map (optional)
        s[k] = resolve(kv[k]) if k in kv else ""
    s.update(s_rank)
    s.setdefault("donor_profile", "")
    s.setdefault("donor_shard_dir", "")
    s["donor_native"] = kv.get("donor_native", "")   # a name beside the shard dir (the --native GGUF of a shardless pack line)
    if not s["donor_shard_dir"]:
        s["donor_shard_dir"] = s["donor_pack"]
    return s


def row_size(ggml_type: int, n_elems: int) -> int:
    if ggml_type in PLAIN:
        block, nbytes, _ = PLAIN[ggml_type]
    else:
        gguf = gguf_mod()
        block, nbytes = gguf.constants.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(ggml_type)]
    if n_elems % block:
        raise ValueError("%d elements are not whole blocks of type %d" % (n_elems, ggml_type))
    return n_elems // block * nbytes


def gguf_mod():
    if GGUF_PY not in sys.path:
        sys.path.insert(0, GGUF_PY)
    import gguf   # noqa: WPS433  (gguf-py from the Strata checkout)
    import gguf.constants, gguf.quants  # noqa: F401
    return gguf


def dequant(raw: np.ndarray, ggml_type: int, rows: int, cols: int) -> np.ndarray:
    """raw: uint8 bytes of rows * row_size(type, cols); returns float32 [rows, cols]."""
    if ggml_type in PLAIN:
        return np.frombuffer(raw.tobytes(), dtype=PLAIN[ggml_type][2]).astype(np.float32).reshape(rows, cols)
    gguf = gguf_mod()
    q = gguf.quants.dequantize(raw.reshape(rows, -1), gguf.GGMLQuantizationType(ggml_type))
    return np.asarray(q, dtype=np.float32).reshape(rows, cols)


def split_set(any_shard: str) -> list:
    """The shards of one model, in order, from any one of them: name-0000K-of-000NN.gguf.  The first shard holds the metadata
    and may hold no tensor at all (unsloth's UD-Q4_K_XL), so callers read metadata from [0] and tensors from whichever shard
    holds them.  A name without "-of-" is a one-file model."""
    d, b = os.path.split(any_shard)
    if "-of-" not in b:
        return [any_shard]
    stem, tail = b.split("-of-", 1)
    count = int(tail[:5])
    ext = tail[5:]                     # ".gguf"
    prefix = stem[:-5]                 # "<model>-" (the five digits of this shard's index are dropped)
    shards = [os.path.join(d, "%s%05d-of-%05d%s" % (prefix, i + 1, count, ext)) for i in range(count)]
    missing = [s for s in shards if not os.path.exists(s)]
    if missing:
        raise FileNotFoundError("missing shards: %s" % missing)
    return shards


def donor_dims(shards: list) -> dict:
    """The donor's widths from its GGUF metadata, under the file's own architecture prefix (general.architecture): the keys
    src/qdh/row.cpp reads through the engine's geometry_from_gguf.  The metadata is read from the first shard of the set (shards[0]),
    not from the shard the pack names.  n_layers is block_count minus <arch>.nextn_predict_layers (the in-file MTP/draft block is the
    last of block_count's blocks; family_layout.hpp and gguf_reader.hpp read it the same way).  Only the keys the reference needs."""
    gguf = gguf_mod()
    shard0 = shards[0]
    r = gguf.GGUFReader(shard0, "r")

    def get(key):
        f = r.fields.get(key)
        if f is None:
            raise KeyError("%s: missing %s" % (shard0, key))
        return int(f.contents())

    arch_field = r.fields.get("general.architecture")
    if arch_field is None:
        raise KeyError("%s: no general.architecture" % shard0)
    arch = arch_field.contents()
    nextn_field = r.fields.get(arch + ".nextn_predict_layers")
    nextn = int(nextn_field.contents()) if nextn_field is not None else 0
    block = get(arch + ".block_count")
    if nextn < 0 or nextn >= block:
        raise ValueError("%s: nextn_predict_layers %d not below block_count %d" % (shard0, nextn, block))
    return {"n_layers": block - nextn, "n_embd": get(arch + ".embedding_length"),
            "n_ff": get(arch + ".expert_feed_forward_length"), "n_expert": get(arch + ".expert_count"),
            "top_k": get(arch + ".expert_used_count")}


def donor_router(shards: list, layer: int, NE: int, Q: int) -> np.ndarray:
    """The donor's router of `layer`: the GGUF tensor blk.<layer>.ffn_gate_inp.weight, [NE, Q] float32 (GGUF dims [Q, NE], dim 0
    fastest), read from whichever shard of the set holds it.  F32, F16 and BF16 are read; another type is refused (the engine
    reads any type with ggml's to_float)."""
    gguf = gguf_mod()
    name = "blk.%d.ffn_gate_inp.weight" % layer
    for shard in shards:
        r = gguf.GGUFReader(shard, "r")
        for t in r.tensors:
            if t.name == name:
                return _router_array(t, name, NE, Q)
    raise ValueError("%s: no tensor %s in any of %d shards" % (shards[0], name, len(shards)))


def _router_array(t, name: str, NE: int, Q: int) -> np.ndarray:
    if list(t.shape) not in ([Q, NE], [NE, Q]):
        raise ValueError("%s has shape %s, want [%d, %d]" % (name, list(t.shape), Q, NE))
    raw = np.asarray(t.data)
    if t.tensor_type == GGML_F32:
        a = raw.astype("<f4").reshape(-1)
    elif t.tensor_type == GGML_F16:
        a = raw.astype("<f2").astype(np.float32).reshape(-1)
    elif t.tensor_type == GGML_BF16:
        u = np.ascontiguousarray(raw).view("<u2").astype(np.uint32) << 16
        a = u.view(np.float32).reshape(-1)
    else:
        raise ValueError("%s is ggml type %d; this reference reads F32, F16 and BF16" % (name, int(t.tensor_type)))
    return np.ascontiguousarray(a.reshape(NE, Q)).astype(np.float32)


def profile_candidates(path: str, layer: int, n_layers: int, NE: int, M: int) -> list:
    """The first M experts of `layer` in a learned profile, in either form the packs carry.  Strata's STRP (the engine's
    read_expert_profile layout: 'STRP', then uint32 version (1), n_layers, n_expert, slots, n_ranked; then n_ranked
    (uint16 layer, uint16 expert) pairs in rank order), or the DS engine's own raw count matrix (the ds1214 pack's
    expert-profile.bin: uint32[n_layers][n_expert] pick counts, no header), which is ranked here most-picked first per
    layer (ties by expert id) - the same order src/qdh/row.cpp's read_donor_profile gives it."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"STRP":
        if len(raw) != 4 * n_layers * NE:
            raise ValueError("%s is neither an STRP list nor %d bytes of uint32 counts" % (path, 4 * n_layers * NE))
        counts = np.frombuffer(raw, dtype="<u4").reshape(n_layers, NE)
        # count descending, ties by expert id - as src/qdh/row.cpp's stable_sort gives it.  The counts are uint32:
        # -counts wraps (a 0 count becomes 0, the smallest), so the negation is done in int64 (a profile with 0-count
        # experts - the dense replay's, baby step 22 - otherwise sorts the zero-count experts first).
        order = np.lexsort((np.arange(NE, dtype=np.int64), -counts[layer].astype(np.int64)))
        out = [int(e) for e in order[:M]]
        if len(out) != M:
            raise ValueError("%s lists %d experts for layer %d; donor_resident asks for %d" % (path, NE, layer, M))
        return out
    version, nl, ne, slots, n_ranked = struct.unpack_from("<5I", raw, 4)
    if version != 1 or nl != n_layers or ne != NE:
        raise ValueError("%s is a version %d %dx%d profile; the donor is %dx%d (version 1)" % (path, version, nl, ne, n_layers, NE))
    out = []
    for i in range(n_ranked):
        lay, ex = struct.unpack_from("<HH", raw, 24 + 4 * i)
        if lay == layer and len(out) < M:
            out.append(ex)
    if len(out) != M:
        raise ValueError("%s lists %d experts for layer %d; donor_resident asks for %d" % (path, len(out), layer, M))
    return out


def leading_int(text: str) -> int:
    """The integer at the start of `text`, read digit by digit and stopped at the first non-digit (as C atoll does): the pack header
    has "(n_expert N, total T; ...", whose count N ends at the comma.  No sign, no spaces: 0 when there is no digit."""
    digits = ""
    for ch in text:
        if not ch.isdigit():
            break
        digits += ch
    return int(digits) if digits else 0


def pack_line(pack_dir: str, layer: int, native: str = "") -> dict:
    """The line of native_experts.txt for `layer`: formats, blob size, and per role (gate, up, down) the offset of expert 0 and
    the shard that holds it, plus the header's expert count (0: none).  Same columns and header rules as src/qdh/row.cpp
    (read_pack_line, check_pack_header); `native` is the spec's donor_native, the shard of a line without a shard column."""
    found = None
    n_hdr = 0
    with open(os.path.join(pack_dir, "native_experts.txt")) as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("#"):
                tag = "# strata native experts v"
                if line.startswith(tag):
                    version = leading_int(line[len(tag):])
                    if version == 5 or version > 7:   # expert_layout.cpp: v5 is another engine's Hadamard pack, above 7 is newer
                        raise ValueError("native_experts.txt is v%d; this reader takes the plain packs up to v4" % version)
                    if version >= 6 or "expert_embd " in line:   # v6/v7 are latent packs
                        raise ValueError("native_experts.txt is a latent pack (expert_embd in its header)")
                if "(n_expert " in line:
                    n_hdr = leading_int(line.split("(n_expert ", 1)[1])
                continue
            if not line:
                continue
            # the line as expert_layout_load reads it: "layer gu dt off blob [go uo do [shard]]", the shard column optional, an
            # empty field (or no column) meaning the --native shard, which is the spec's donor_native (row.cpp read_pack_line)
            fields = line.split()
            if int(fields[0]) != layer:
                continue
            if found is not None:
                raise ValueError("native_experts.txt names layer %d twice" % layer)
            if len(fields) < 8:
                raise ValueError("layer %d line has no gate/up/down GGUF offsets (a v1 pack; the row needs them)" % layer)
            if len(fields) > 9:
                raise ValueError("layer %d line has more columns than this reader knows" % layer)
            gt, dt, off, blob, go, uo, do = (int(x) for x in fields[1:8])
            file = fields[8] if len(fields) == 9 else ""
            parts = file.split(",")
            if len(parts) == 1:
                parts = parts * 3
            if len(parts) != 3:
                raise ValueError("layer %d: the shard column is one name or gate,up,down" % layer)
            parts = [p if p else native for p in parts]
            if any(p == "" for p in parts):
                raise ValueError("layer %d names no shard and the spec has no donor_native (the GGUF the offsets are in)" % layer)
            found = {"gu": gt, "dt": dt, "blob": blob, "off": [go, uo, do], "shard": parts, "n_expert_hdr": n_hdr}
    if found is None:
        raise ValueError("native_experts.txt has no line for layer %d" % layer)
    return found


def load_npy(path: str, shape: tuple) -> np.ndarray:
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.float32:
        raise ValueError("%s is %s, want float32" % (path, a.dtype))
    if tuple(a.shape) != tuple(shape):
        raise ValueError("%s has shape %s, want %s" % (path, a.shape, shape))
    return np.ascontiguousarray(a)


def load_map(spec: dict, name: str, din: int, dout: int) -> dict:
    """A map as the engine holds it: {"W": [din, dout]} (dense) or {"U": [din, r], "V": [r, dout]} (low rank, W = U V)."""
    if spec[name + "_rank"] == 0:
        return {"W": load_npy(spec[name + "_W"], (din, dout))}
    r = spec[name + "_rank"]
    return {"U": load_npy(spec[name + "_U"], (din, r)), "V": load_npy(spec[name + "_V"], (r, dout))}


def map_apply(m: dict, x: np.ndarray, mean_in: np.ndarray, mean_out: np.ndarray) -> np.ndarray:
    """(x - mean_in) @ W + mean_out, or ((x - mean_in) @ U) @ V + mean_out, for x [n, din] float32."""
    z = (x - mean_in).astype(np.float32)
    if "W" in m:
        y = z @ m["W"]
    else:
        y = (z @ m["U"]) @ m["V"]
    return (y + mean_out).astype(np.float32)


def expert_blob(L: dict, shard_dir: str, layer: int, e: int, Q: int, F: int) -> tuple:
    """The gate [F, Q], up [F, Q], down [Q, F] float32 of expert e of `layer` (the pack's three slices, as the engine reads them)."""
    gate_row, down_row = row_size(L["gu"], Q), row_size(L["dt"], F)
    role_bytes = [F * gate_row, F * gate_row, Q * down_row]
    if 2 * role_bytes[0] + role_bytes[2] != L["blob"]:
        raise ValueError("layer %d blob is %d B but the donor's n_embd %d / n_ff %d make %d B (the GGUF and the pack disagree)"
                         % (layer, L["blob"], Q, F, 2 * role_bytes[0] + role_bytes[2]))
    roles = []
    for r in range(3):
        path = os.path.join(shard_dir, L["shard"][r])
        at = L["off"][r] + e * role_bytes[r]
        raw = np.fromfile(path, dtype=np.uint8, count=role_bytes[r], offset=at)
        if raw.size != role_bytes[r]:
            raise ValueError("short read of role %d of layer %d expert %d in %s" % (r, layer, e, path))
        roles.append(dequant(raw, L["gu"], F, Q) if r < 2 else dequant(raw, L["dt"], Q, F))
    return roles[0], roles[1], roles[2]


def load_row(spec: dict, host_n_embd: int) -> dict:
    """Everything the row needs: the maps, the candidate experts (gate, up, down float32) and, in router mode, the donor router.
    Widths, expert and layer counts come from the donor's GGUF (donor_dims), as in src/qdh/row.cpp."""
    L = pack_line(spec["donor_pack"], spec["donor_layer"], spec["donor_native"])
    shard_dir = spec["donor_shard_dir"] or spec["donor_pack"]
    shards = split_set(os.path.join(shard_dir, L["shard"][0]))   # the whole model; the pack's shard names any one of them
    D = donor_dims(shards)   # the donor's own GGUF (metadata from shards[0]), as the engine reads it
    H, Q, F, NE = host_n_embd, D["n_embd"], D["n_ff"], D["n_expert"]
    if spec["donor_layer"] >= D["n_layers"] or spec["donor_expert"] >= NE or max(spec["donor_experts"] or [0]) >= NE:
        raise ValueError("donor layer or expert is out of the donor's range")
    if L["n_expert_hdr"] not in (0, NE):
        raise ValueError("native_experts.txt has %d experts per layer, the donor's GGUF says %d" % (L["n_expert_hdr"], NE))
    for key, have in (("donor_n_embd", Q), ("donor_n_ff", F), ("donor_n_expert", NE)):
        if spec[key] and spec[key] != have:
            raise ValueError("spec %s %d differs from the donor's GGUF (%d)" % (key, spec[key], have))
    router = spec["donor_top_n"] > 0
    if router and spec["donor_top_n"] > D["top_k"]:
        raise ValueError("donor_top_n %d is above the donor's top-k %d" % (spec["donor_top_n"], D["top_k"]))
    # baby step 27's supported map: the donor's own state (in PCA coordinates) joins the host's state at the row's input
    supp = None
    if spec["supp_W"]:
        in_mean = np.load(spec["supp_in_mean"], allow_pickle=False).astype(np.float32)
        din_s = in_mean.size
        supp = {"W": np.load(spec["supp_W"], allow_pickle=False).astype(np.float32),
                "in_mean": in_mean,
                "out_mean": np.load(spec["supp_out_mean"], allow_pickle=False).astype(np.float32),
                "mu": np.load(spec["supp_pca_mu"], allow_pickle=False).astype(np.float32),
                "V": np.load(spec["supp_pca_V"], allow_pickle=False).astype(np.float32)}
        if supp["W"].shape != (din_s, Q):
            raise ValueError("supp_W is %s, want [%d, %d]" % (supp["W"].shape, din_s, Q))
        if supp["V"].shape != (Q, din_s - H):
            raise ValueError("supp_pca_V is %s, want [%d, %d]" % (supp["V"].shape, Q, din_s - H))
    if not router:
        cand = [spec["donor_expert"]]
    elif spec["donor_profile"]:
        cand = profile_candidates(spec["donor_profile"], spec["donor_layer"], D["n_layers"], NE, spec["donor_resident"])
    else:
        cand = list(spec["donor_experts"])
    if len(set(cand)) != len(cand):
        raise ValueError("the candidate experts repeat an expert")
    # a large candidate set (the full donor, 384 experts = 54 GiB dequantised) is read lazily: the raw blob of an expert is
    # dequantised when a row picks it and kept in a small cache, so the check fits in a few GiB (Claude, 27 Dec)
    lazy = len(cand) > 32
    experts = {} if lazy else {e: expert_blob(L, shard_dir, spec["donor_layer"], e, Q, F) for e in cand}
    return {
        "H": H, "Q": Q, "F": F, "NE": NE, "router": router, "top_n": spec["donor_top_n"], "renorm": spec["donor_renorm"],
        "cand": cand, "cand_set": set(cand), "experts": experts,
        "lazy": (L, shard_dir, spec["donor_layer"]) if lazy else None,
        "router_W": donor_router(shards, spec["donor_layer"], NE, Q) if router else None,
        "fwd": load_map(spec, "fwd", H, Q), "bwd": load_map(spec, "bwd", Q, H),
        "fwd_in": load_npy(spec["fwd_in_mean"], (H,)), "fwd_out": load_npy(spec["fwd_out_mean"], (Q,)),
        "bwd_in": load_npy(spec["bwd_in_mean"], (Q,)), "bwd_out": load_npy(spec["bwd_out_mean"], (H,)),
        "g": np.float32(spec["weight"]), "fixed_e": spec["donor_expert"],
        "supp": supp, "picks": 0, "missed": 0,
    }


def silu(z: np.ndarray) -> np.ndarray:
    return z / (np.float32(1.0) + np.exp(-z))


def get_expert(R: dict, e: int) -> tuple:
    """Expert e's (gate, up, down) float32: from the cache, dequantised from its raw blob on first use (lazy rows only)."""
    ex = R["experts"]
    if e in ex:
        return ex[e]
    L, shard_dir, layer = R["lazy"]
    g_, u_, d_ = expert_blob(L, shard_dir, layer, e, R["Q"], R["F"])
    ex[e] = (g_, u_, d_)
    if len(ex) > 16:                      # keep at most 16 experts (16 x 142 MiB) resident
        ex.pop(next(iter(ex)))
    return ex[e]


def donor_ye(R: dict, q: np.ndarray) -> np.ndarray:
    """ye for one token's q [Q]: the expert (fixed mode), or the sum over the donor router's picks in the candidate set of w * expert(q)
    (router mode, METHOD section 1 and row.hpp).  Ties in the router's order go to the lower index (a stable sort of -p)."""
    if not R["router"]:
        g_, u_, d_ = R["experts"][R["fixed_e"]]
        h = silu(q @ g_.T) * (q @ u_.T)
        R.setdefault("log", []).append(([R["fixed_e"]], [1.0]))
        return (h @ d_.T).astype(np.float32)
    logits = (R["router_W"] @ q).astype(np.float32)
    p = np.exp(logits - logits.max()).astype(np.float32)
    p = (p / p.sum(dtype=np.float32)).astype(np.float32)
    picks = np.argsort(-p, kind="stable")[: R["top_n"]]
    w = p[picks].astype(np.float32)
    if R["renorm"]:
        w = (w / max(float(w.sum(dtype=np.float32)), 2.0 ** -14)).astype(np.float32)
    ye = np.zeros(R["Q"], dtype=np.float32)
    R.setdefault("log", []).append(([int(e) for e in picks], [float(v) if int(e) in R["cand_set"] else 0.0 for e, v in zip(picks, w)]))
    for e, we in zip(picks, w):
        R["picks"] += 1
        if int(e) not in R["cand_set"]:
            R["missed"] += 1
            continue
        g_, u_, d_ = get_expert(R, int(e))
        h = silu(q @ g_.T) * (q @ u_.T)
        ye = ye + we * (h @ d_.T).astype(np.float32)
    return ye.astype(np.float32)


def row_y(R: dict, x: np.ndarray, dstate: np.ndarray = None) -> np.ndarray:
    """y (unweighted) for x [n, H] (float32): the map, the donor's expert(s), the map back.  R["log"] gets each row's (picks, weights).
    With the supported map (R["supp"]), dstate [n, donor_n_embd] is the donor's own state at the token: it enters as its top
    PCA components beside the host's state (the engine gathers them per position; the check passes them by position)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, R["H"])
    if R["supp"] is not None:
        S = R["supp"]
        if dstate is None:
            raise ValueError("the spec has a supported map but no donor states were given")
        dpc = ((np.asarray(dstate, dtype=np.float32).reshape(-1, S["mu"].size) - S["mu"]) @ S["V"]).astype(np.float32)
        q = map_apply({"W": S["W"]}, np.hstack([x, dpc]), S["in_mean"], S["out_mean"])
    else:
        q = map_apply(R["fwd"], x, R["fwd_in"], R["fwd_out"])
    ye = np.stack([donor_ye(R, q[t]) for t in range(q.shape[0])])
    return map_apply(R["bwd"], ye, R["bwd_in"], R["bwd_out"])


def apply_row(R: dict, x: np.ndarray, routed: np.ndarray, bo: np.ndarray) -> np.ndarray:
    """What the engine leaves in the host's row: bo + g * (y - routed).  g = 0: bo unchanged (no compute, no add)."""
    bo = np.asarray(bo, dtype=np.float32)
    if R["g"] == 0.0:
        return bo.copy()
    y = row_y(R, x)
    routed = np.asarray(routed, dtype=np.float32).reshape(y.shape)
    return (bo + R["g"] * (y - routed)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------------
def write_meta_gguf(path: str, arch: str, n_layers: int, Q: int, F: int, NE: int, raw: bytes = b"", router: tuple = None,
                    top_k: int = 3, nextn: int = 0, meta: bool = True) -> int:
    """A GGUF holding the keys donor_dims reads (block_count counts the nextn block when nextn > 0) and, optionally, one router
    tensor (name, float32 [NE, Q]); then `raw` (the expert bytes, as a shard's tensor data would be).  meta=False writes no
    general.architecture and no keys: a tensor-only shard of a split model.  Returns the byte offset where `raw` starts: the
    pack's offsets are absolute."""
    gguf = gguf_mod()
    w = gguf.GGUFWriter(path, arch if meta else None)
    if meta:
        w.add_uint32(arch + ".block_count", n_layers)
        w.add_uint32(arch + ".embedding_length", Q)
        w.add_uint32(arch + ".expert_feed_forward_length", F)
        w.add_uint32(arch + ".expert_count", NE)
        w.add_uint32(arch + ".expert_used_count", top_k)
        if nextn:
            w.add_uint32(arch + ".nextn_predict_layers", nextn)
    if router is not None:
        w.add_tensor(router[0], router[1].astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    base = os.path.getsize(path)
    with open(path, "ab") as f:
        f.write(raw)
    return base


def selftest() -> None:
    rng = np.random.default_rng(7)
    H, Q, F, NE, NL = 8, 12, 6, 4, 2            # tiny shapes; the real ones come from the donor's GGUF
    arch = "qwen35moe"                          # any architecture name: the reader takes the prefix from the file
    with tempfile.TemporaryDirectory(prefix="qdh_row_selftest_") as tmp:
        # the expert bytes: F32 gate [NE, F, Q], up [NE, F, Q], down [NE, Q, F]
        gate = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
        up = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
        down = rng.standard_normal((NE, Q, F)).astype(np.float32) * 0.5
        g_bytes = gate.size * 4
        # form 1: one shard with the three roles back to back (layer 0 offsets: base, base + gate bytes, base + gate + up bytes)
        raw1 = gate.astype("<f4").tobytes() + up.astype("<f4").tobytes() + down.astype("<f4").tobytes()
        rW = rng.standard_normal((NE, Q)).astype(np.float32) * 0.5   # the donor router of layer 0 (form 1) and layer 1 (form 2)
        # block_count counts one nextn (draft) block on top of the NL trunk blocks, as a qwen35moe / qwen4exp file does
        base1 = write_meta_gguf(os.path.join(tmp, "one.gguf"), arch, NL + 1, Q, F, NE, raw1,
                                router=("blk.0.ffn_gate_inp.weight", rW), nextn=1)
        # form 2: the three roles in three shards (layer 1, the "gate,up,down" column)
        bases = []
        rW1 = rng.standard_normal((NE, Q)).astype(np.float32) * 0.5
        for nm, arr in zip(("g.gguf", "u.gguf", "d.gguf"), (gate, up, down)):
            rt = ("blk.1.ffn_gate_inp.weight", rW1) if nm == "g.gguf" else None
            bases.append(write_meta_gguf(os.path.join(tmp, nm), arch, NL + 1, Q, F, NE, arr.astype("<f4").tobytes(), router=rt,
                                         nextn=1))
        blob = 2 * (F * Q * 4) + Q * F * 4
        with open(os.path.join(tmp, "native_experts.txt"), "w") as f:
            f.write("# strata native experts v4: test pack (n_expert %d)\n" % NE)
            f.write("0 0 0 0 %d %d %d %d one.gguf\n" % (blob, base1, base1 + g_bytes, base1 + 2 * g_bytes))
            f.write("1 0 0 0 %d %d %d %d g.gguf,u.gguf,d.gguf\n" % (blob, bases[0], bases[1], bases[2]))
        # the maps (the shapes align.py writes)
        maps = {
            "fwd_W": rng.standard_normal((H, Q)).astype(np.float32) * 0.3,
            "fwd_in_mean": rng.standard_normal(H).astype(np.float32),
            "fwd_out_mean": rng.standard_normal(Q).astype(np.float32),
            "bwd_W": rng.standard_normal((Q, H)).astype(np.float32) * 0.3,
            "bwd_in_mean": rng.standard_normal(Q).astype(np.float32),
            "bwd_out_mean": rng.standard_normal(H).astype(np.float32),
        }
        for k, v in maps.items():
            np.save(os.path.join(tmp, k + ".npy"), v)

        def write_spec(name: str, layer: int, expert: int, weight: float, extra: tuple = ()) -> str:
            p = os.path.join(tmp, name)
            lines = ["host_layer 3", "donor_layer %d" % layer, "weight %r" % weight, "donor_pack %s" % tmp] + list(extra)
            if expert >= 0:   # fixed mode; router-mode specs pass -1
                lines.append("donor_expert %d" % expert)
            lines += ["%s %s.npy" % (k, k) for k in maps]
            with open(p, "w") as f:
                f.write("\n".join(lines) + "\n")
            return p

        x = rng.standard_normal((3, H)).astype(np.float32)
        host = rng.standard_normal((3, H)).astype(np.float32)
        routed = rng.standard_normal((3, H)).astype(np.float32)

        def brute(ga, ua, da, xx):
            q = (xx - maps["fwd_in_mean"]) @ maps["fwd_W"] + maps["fwd_out_mean"]
            h = silu(q @ ga.T) * (q @ ua.T)
            ye = h @ da.T
            return (ye - maps["bwd_in_mean"]) @ maps["bwd_W"] + maps["bwd_out_mean"]

        # (a) form 1, expert 2 of layer 0, g = 0.75: the engine's formula against an independent evaluation from the arrays
        R = load_row(load_spec(write_spec("s1.txt", 0, 2, 0.75)), H)
        want = host + 0.75 * (brute(gate[2], up[2], down[2], x) - routed)
        err = float(np.max(np.abs(apply_row(R, x, routed, host) - want)))
        assert err < 1e-4, "form 1 mismatch %g" % err
        print("ok  form 1 (one shard): max |bo' - brute| = %.2e" % err)

        # (b) form 2, expert 1 of layer 1 (three shards), g = 0.5
        R2 = load_row(load_spec(write_spec("s2.txt", 1, 1, 0.5)), H)
        want2 = host + 0.5 * (brute(gate[1], up[1], down[1], x) - routed)
        err2 = float(np.max(np.abs(apply_row(R2, x, routed, host) - want2)))
        assert err2 < 1e-4, "form 2 mismatch %g" % err2
        print("ok  form 2 (gate,up,down shards): max |bo' - brute| = %.2e" % err2)

        # (b2) the older pack format (v3 header, 8 columns: no shard column) and an empty shard field: both read the --native shard
        # (donor_native), as the engine's expert_layout_load does; a spec without donor_native is refused by name
        for nm, shard_col in (("old8", ""), ("oldempty", " ,,")):
            os.makedirs(os.path.join(tmp, nm), exist_ok=True)
            with open(os.path.join(tmp, nm, "native_experts.txt"), "w") as f:
                f.write("# strata native experts v3: test pack (n_expert %d, total 1234; absolute offsets in one.gguf)\n" % NE)
                f.write("0 0 0 0 %d %d %d %d%s\n" % (blob, base1, base1 + g_bytes, base1 + 2 * g_bytes, shard_col))
            lines = ["host_layer 3", "donor_layer 0", "donor_expert 2", "weight 0.75", "donor_pack %s" % os.path.join(tmp, nm),
                     "donor_shard_dir %s" % tmp, "donor_native one.gguf"] + ["%s %s.npy" % (k, k) for k in maps]
            p_old = os.path.join(tmp, "old_%s.txt" % nm)
            with open(p_old, "w") as f:
                f.write("\n".join(lines) + "\n")
            Rold = load_row(load_spec(p_old), H)
            errold = float(np.max(np.abs(apply_row(Rold, x, routed, host) - want)))
            assert errold < 1e-4, "%s mismatch %g" % (nm, errold)
            print("ok  pack line without a shard column (%s): reads donor_native, max |bo' - brute| = %.2e" % (nm, errold))
        no_native = [l for l in lines if not l.startswith("donor_native")]
        with open(os.path.join(tmp, "old_nonative.txt"), "w") as f:
            f.write("\n".join(no_native) + "\n")
        try:
            load_row(load_spec(os.path.join(tmp, "old_nonative.txt")), H)
            raise AssertionError("a shardless line without donor_native was accepted")
        except ValueError as e:
            assert "donor_native" in str(e), str(e)
            print("ok  shardless line without donor_native refused: %s" % e)

        # (c) g = 0: the host row is unchanged, bit for bit
        R0 = load_row(load_spec(write_spec("s0.txt", 0, 2, 0.0)), H)
        assert np.array_equal(apply_row(R0, x, routed, host), host), "g = 0 changed the row"
        print("ok  g = 0: the host row is bit-identical")

        # (d) a map of the wrong dtype is refused
        np.save(os.path.join(tmp, "bad_fwd.npy"), maps["fwd_W"].astype(np.float64))
        spb = write_spec("sb.txt", 0, 2, 0.5)
        with open(spb) as f:
            txt = f.read().replace("fwd_W fwd_W.npy", "fwd_W bad_fwd.npy")
        with open(spb, "w") as f:
            f.write(txt)
        try:
            load_row(load_spec(spb), H)
            raise AssertionError("a float64 map was accepted")
        except ValueError as e:
            print("ok  float64 map refused: %s" % str(e)[:90])

        # (e) an optional donor_n_ff check that the donor's GGUF contradicts is refused
        try:
            load_row(load_spec(write_spec("sw.txt", 0, 2, 0.5, extra=("donor_n_ff %d" % (F + 2),))), H)
            raise AssertionError("a wrong donor_n_ff was accepted")
        except ValueError as e:
            print("ok  wrong donor_n_ff refused: %s" % str(e)[:90])

        # (f) an optional donor_n_expert check that the donor's GGUF contradicts is refused
        try:
            load_row(load_spec(write_spec("sn.txt", 0, 2, 0.5, extra=("donor_n_expert %d" % (NE + 1),))), H)
            raise AssertionError("a wrong donor_n_expert was accepted")
        except ValueError as e:
            print("ok  wrong donor_n_expert refused: %s" % str(e)[:90])

        # (h) router mode: donor_top_n 2 over the candidate set {0, 2, 3} (expert 1 is not resident): the donor's own picks decide
        def brute_router(W, ga_list, xx, renorm, K, cand):
            """(y rows, the total of picks outside cand): the router, the picks and their weights written out one by one."""
            q = (xx - maps["fwd_in_mean"]) @ maps["fwd_W"] + maps["fwd_out_mean"]
            outs, missed = [], 0
            for qt in q:
                lg = W @ qt
                p = np.exp(lg - lg.max()); p = p / p.sum()
                order = sorted(range(NE), key=lambda e: (-p[e], e))[:K]
                w = np.array([p[e] for e in order])
                if renorm:
                    w = w / max(w.sum(), 2.0 ** -14)
                ye = np.zeros(Q)
                for e, we in zip(order, w):
                    if e in cand:
                        ye += we * (silu(qt @ ga_list[e][0].T) * (qt @ ga_list[e][1].T)) @ ga_list[e][2].T
                    else:
                        missed += 1
                outs.append((ye - maps["bwd_in_mean"]) @ maps["bwd_W"] + maps["bwd_out_mean"])
            return np.stack(outs), missed

        ex = {e: (gate[e], up[e], down[e]) for e in range(NE)}
        for renorm in (0, 1):
            extra = ("donor_top_n 2", "donor_renorm %d" % renorm, "donor_experts 0, 2 3")
            Rr = load_row(load_spec(write_spec("sr%d.txt" % renorm, 0, -1, 0.5, extra=extra)), H)
            got = row_y(Rr, x)
            want_y, want_missed = brute_router(rW, ex, x, renorm, 2, {0, 2, 3})
            err_r = float(np.max(np.abs(got - want_y)))
            assert err_r < 1e-4, "router mode (renorm %d) mismatch %g" % (renorm, err_r)
            assert Rr["missed"] == want_missed, (Rr["missed"], want_missed)
            print("ok  router mode, donor_renorm %d: max |y - brute| = %.2e  (picks %d, missed %d)" % (renorm, err_r, Rr["picks"], Rr["missed"]))

        # (h2) a candidate set without the donor's top pick of token 0: the misses are counted and weigh 0
        q0 = (x[0] - maps["fwd_in_mean"]) @ maps["fwd_W"] + maps["fwd_out_mean"]
        lg0 = rW @ q0
        top0 = int(np.argmax(lg0))
        cand_m = [e for e in range(NE) if e != top0]
        Rm = load_row(load_spec(write_spec("sx.txt", 0, -1, 0.5, extra=("donor_top_n 2", "donor_experts %s" % " ".join(map(str, cand_m))))), H)
        want_m, miss_m = brute_router(rW, ex, x, 0, 2, set(cand_m))
        err_m = float(np.max(np.abs(row_y(Rm, x) - want_m)))
        assert err_m < 1e-4 and miss_m >= 1 and Rm["missed"] == miss_m, (err_m, miss_m, Rm["missed"])
        print("ok  router mode, top pick %d not resident: max |y - brute| = %.2e, missed %d (brute %d)" % (top0, err_m, Rm["missed"], miss_m))

        # (i) router mode with a learned profile: STRP, the first 2 experts of layer 0 in rank order are {3, 1}
        prof = os.path.join(tmp, "profile-learned.bin")
        ranked = [(0, 3), (1, 0), (0, 1), (0, 2)]
        with open(prof, "wb") as f:
            f.write(b"STRP" + struct.pack("<5I", 1, NL, NE, len(ranked), len(ranked)))
            for lay, ex_ in ranked:
                f.write(struct.pack("<HH", lay, ex_))
            f.write(struct.pack("<%di" % (NL * NE), *([-1] * (NL * NE))))
        Rp = load_row(load_spec(write_spec("sp.txt", 0, -1, 0.5, extra=("donor_top_n 2", "donor_resident 2", "donor_profile profile-learned.bin"))), H)
        assert Rp["cand"] == [3, 1], Rp["cand"]
        want_p, _ = brute_router(rW, ex, x, 0, 2, {3, 1})   # (the profile's two experts)
        err_p = float(np.max(np.abs(row_y(Rp, x) - want_p)))
        assert err_p < 1e-4, "profile router mismatch %g" % err_p
        print("ok  router mode, donor_resident 2 from the profile (candidates %s): max |y - brute| = %.2e" % (Rp["cand"], err_p))

        # (j) two modes in one spec are refused
        try:
            load_spec(write_spec("sm.txt", 0, 2, 0.5, extra=("donor_top_n 2", "donor_experts 0 1")))
            raise AssertionError("donor_expert and donor_top_n were accepted together")
        except ValueError as e:
            print("ok  fixed and router keys together refused: %s" % str(e)[:80])

        # (k) the dump check: a dump written in the engine's layout from this reference agrees; a corrupted y is reported
        xs = rng.standard_normal((4, H)).astype(np.float32)
        rs = rng.standard_normal((4, H)).astype(np.float32)
        Rk = load_row(load_spec(write_spec("sd.txt", 0, -1, 0.5, extra=("donor_top_n 2", "donor_experts 0 2 3"))), H)
        Rk["log"] = []
        yk = row_y(Rk, xs)
        pk = np.array([lg[0] for lg in Rk["log"]], dtype=np.int32)
        wk = np.array([lg[1] for lg in Rk["log"]], dtype=np.float32)
        dpath = os.path.join(tmp, "dump.bin")
        write_dump_ref(dpath, H, 2, xs, rs, yk, pk, wk)
        worst = check_dump(dpath, os.path.join(tmp, "sd.txt"), quiet=True)["worst_rel"]
        assert worst < 1e-5, worst
        bad = yk.copy()
        bad[2, 3] += 0.5
        write_dump_ref(dpath, H, 2, xs, rs, bad, pk, wk)
        assert check_dump(dpath, os.path.join(tmp, "sd.txt"), quiet=True)["worst_rel"] > 1e-2
        print("ok  dump check: agreement %.1e; a corrupted y is reported" % worst)

        # (l) low-rank maps (fwd_U, fwd_V with fwd_rank 3): the same map as W = U V, so the result equals the dense brute force
        Uf = rng.standard_normal((H, 3)).astype(np.float32) * 0.3
        Vf = rng.standard_normal((3, Q)).astype(np.float32) * 0.5
        np.save(os.path.join(tmp, "lr_fU.npy"), Uf)
        np.save(os.path.join(tmp, "lr_fV.npy"), Vf)
        lines = ["host_layer 3", "donor_layer 0", "donor_expert 2", "weight 0.5", "donor_pack %s" % tmp, "fwd_U lr_fU.npy",
                 "fwd_V lr_fV.npy", "fwd_rank 3", "fwd_in_mean fwd_in_mean.npy", "fwd_out_mean fwd_out_mean.npy",
                 "bwd_W bwd_W.npy", "bwd_in_mean bwd_in_mean.npy", "bwd_out_mean bwd_out_mean.npy"]
        with open(os.path.join(tmp, "slr.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        Rl = load_row(load_spec(os.path.join(tmp, "slr.txt")), H)
        Wf = (Uf @ Vf).astype(np.float32)
        qb = (x - maps["fwd_in_mean"]) @ Wf + maps["fwd_out_mean"]
        yb = (silu(qb @ gate[2].T) * (qb @ up[2].T)) @ down[2].T
        yb = (yb - maps["bwd_in_mean"]) @ maps["bwd_W"] + maps["bwd_out_mean"]
        err_l = float(np.max(np.abs(row_y(Rl, x) - yb)))
        assert err_l < 1e-4, "low-rank fwd mismatch %g" % err_l
        print("ok  low-rank fwd map (rank 3) = dense U V: max |y - brute| = %.2e" % err_l)

        # (g) g outside [0, 1] is refused
        try:
            load_spec(write_spec("sg.txt", 0, 2, 1.5))
            raise AssertionError("g = 1.5 was accepted")
        except ValueError as e:
            print("ok  g = 1.5 refused: %s" % str(e)[:90])

        # (m) the nextn block is in block_count: one.gguf has NL + 1 blocks and nextn 1, so the donor has NL layers
        D1 = donor_dims(split_set(os.path.join(tmp, "one.gguf")))
        assert D1["n_layers"] == NL, D1
        print("ok  nextn block counted in block_count: donor layers %d = block_count %d - nextn 1" % (D1["n_layers"], NL + 1))

        # (n) metadata in a tensor-less first shard: ss-00001 has the keys and no tensor; ss-00002 has the router and the expert
        # bytes and no general.architecture (the pack names ss-00002, as the UD-Q4_K_XL pack names shard 2)
        sd = os.path.join(tmp, "split")
        os.mkdir(sd)
        write_meta_gguf(os.path.join(sd, "ss-00001-of-00002.gguf"), arch, NL + 1, Q, F, NE, nextn=1)
        b2 = write_meta_gguf(os.path.join(sd, "ss-00002-of-00002.gguf"), arch, NL, Q, F, NE, raw1,
                             router=("blk.0.ffn_gate_inp.weight", rW), meta=False)
        with open(os.path.join(sd, "native_experts.txt"), "w") as f:
            f.write("# strata native experts v4: test pack (n_expert %d)\n" % NE)
            f.write("0 0 0 0 %d %d %d %d ss-00002-of-00002.gguf\n" % (blob, b2, b2 + g_bytes, b2 + 2 * g_bytes))
        for k, v in maps.items():
            np.save(os.path.join(sd, k + ".npy"), v)
        head = ["host_layer 3", "donor_layer 0", "weight 0.5", "donor_pack %s" % sd] + ["%s %s.npy" % (k, k) for k in maps]
        with open(os.path.join(sd, "fixed.txt"), "w") as f:
            f.write("\n".join(head + ["donor_expert 1"]) + "\n")
        Rs = load_row(load_spec(os.path.join(sd, "fixed.txt")), H)
        assert Rs["Q"] == Q and Rs["F"] == F and Rs["NE"] == NE, (Rs["Q"], Rs["F"], Rs["NE"])
        assert np.array_equal(Rs["experts"][1][0], gate[1]) and np.array_equal(Rs["experts"][1][2], down[1])
        with open(os.path.join(sd, "router.txt"), "w") as f:
            f.write("\n".join(head + ["donor_top_n 2", "donor_experts 0 1 2"]) + "\n")
        Rsr = load_row(load_spec(os.path.join(sd, "router.txt")), H)
        assert np.array_equal(Rsr["router_W"], rW.astype(np.float32)), "router read from the tensor-only shard differs"
        print("ok  metadata in a tensor-less first shard: experts and router read from the shard that holds them")
    print("row_ref selftest OK")


def write_dump_ref(path: str, H: int, top_n: int, x: np.ndarray, routed: np.ndarray, y: np.ndarray, picks: np.ndarray,
                   w: np.ndarray) -> None:
    """The layout of src/qdh/row.cpp write_dump_file: "QDHD", u32 1, u32 H, u32 n, u32 top_n; then x, routed, y [n][H] f32; picks
    [n][top_n] i32; weights [n][top_n] f32 (little-endian)."""
    n = x.shape[0]
    with open(path, "wb") as f:
        f.write(b"QDHD" + struct.pack("<4I", 1, H, n, top_n))
        f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(routed, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(picks, dtype="<i4").tobytes())
        f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())


def read_dump(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"QDHD":
        raise ValueError("%s is not a QDH dump" % path)
    version, H, n, K = struct.unpack_from("<4I", raw, 4)
    if version != 1:
        raise ValueError("%s is dump version %d; this reader takes 1" % (path, version))
    at = 20
    out = {"H": H, "n": n, "K": K}
    for name, dt, count in (("x", "<f4", n * H), ("routed", "<f4", n * H), ("y", "<f4", n * H), ("picks", "<i4", n * K),
                            ("w", "<f4", n * K)):
        out[name] = np.frombuffer(raw, dtype=dt, count=count, offset=at).copy()
        at += count * 4
    if at != len(raw):
        raise ValueError("%s has %d bytes; the header says %d" % (path, len(raw), at))
    out["x"] = out["x"].reshape(n, H)
    out["routed"] = out["routed"].reshape(n, H)
    out["y"] = out["y"].reshape(n, H)
    out["picks"] = out["picks"].reshape(n, K)
    out["w"] = out["w"].reshape(n, K)
    return out


def check_dump(dump_path: str, spec_path: str, quiet: bool = False, state_dir: str = "", pos: list = None) -> dict:
    """The engine's dump against this reference: y recomputed from the dumped x with the spec's maps, candidates and router.  Per row:
    max |dy|, relative error (max |dy| against max |y| of the engine's row), cosine, and whether the picks and weights agree.  Pooled
    over all rows: the relative error of the whole block (||dy|| / ||y||) and the cosine of the flattened rows.  The engine's prompt
    path runs the CPU expert on quantised activations and the device path on fp16 weights, so these are not expected to be exact:
    the numbers are the report; a bar is set by the caller (--tol).  Returns {"worst_rel", "pooled_rel", "pooled_cos", "min_cos",
    "picks_agree", "n"}."""
    D = read_dump(dump_path)
    sp = load_spec(spec_path)
    R = load_row(sp, D["H"])
    R["log"] = []
    # baby step 27's supported map: the donor's own state at each dumped row's position (donor_idx.bin + state_L<L>.bin)
    dstate = None
    if R["supp"] is not None:
        sdir = state_dir or sp["donor_state_dir"]
        if not sdir:
            raise ValueError("the spec has a supported map but no donor states (give --state-dir or donor_state_dir)")
        if pos is None:
            raise ValueError("the supported map needs --pos: the host position of each dumped row")
        with open(os.path.join(sdir, "donor_idx.bin"), "rb") as f:
            import struct
            donor_idx = np.frombuffer(f.read(), dtype="<i4")
        Dn = R["Q"]
        with open(os.path.join(sdir, "state_L%d.bin" % sp["donor_layer"]), "rb") as f:
            states = np.frombuffer(f.read(), dtype="<f4").reshape(-1, Dn)
        dstate = np.zeros((D["n"], Dn), dtype=np.float32)
        for t in range(D["n"]):
            j = donor_idx[pos[t]] if pos[t] >= 0 and pos[t] < len(donor_idx) else -1
            if 0 <= j < len(states):
                dstate[t] = states[j]
        print("donor states: %d rows gathered from %s (donor layer %d, %d states)" % (D["n"], sdir, sp["donor_layer"], len(states)))
    y_ref = row_y(R, D["x"], dstate)
    worst = 0.0
    cos_min = 1.0
    picks_ok = 0
    sq_err = sq_ref = sq_eng = dot = 0.0
    for t in range(D["n"]):
        yd, yr = D["y"][t].astype(np.float64), y_ref[t].astype(np.float64)
        dmax = float(np.max(np.abs(yr - yd)))
        rel = dmax / max(float(np.max(np.abs(yd))), 1e-30)
        cos = float(np.dot(yr, yd) / max(np.linalg.norm(yr) * np.linalg.norm(yd), 1e-30))
        pk, wt = R["log"][t]
        same = list(D["picks"][t]) == list(pk) and np.allclose(D["w"][t], wt, rtol=1e-4, atol=1e-7)
        worst = max(worst, rel)
        cos_min = min(cos_min, cos)
        picks_ok += int(same)
        sq_err += float(np.sum((yr - yd) ** 2))
        sq_ref += float(np.sum(yr ** 2))
        sq_eng += float(np.sum(yd ** 2))
        dot += float(np.dot(yr, yd))
        if not quiet:
            print("row %3d: max|dy| %.3e  rel %.3e  cos %.7f  picks %s %s" % (t, dmax, rel, cos, list(D["picks"][t]),
                                                                          "agree" if same else "DIFFER from %s" % list(pk)))
    pooled_rel = (sq_err ** 0.5) / max(sq_eng ** 0.5, 1e-30)
    pooled_cos = dot / max((sq_ref ** 0.5) * (sq_eng ** 0.5), 1e-30)
    print("%d rows: per-row rel worst %.3e, cos min %.7f; pooled rel %.3e, pooled cos %.7f; picks agree %d of %d"
          % (D["n"], worst, cos_min, pooled_rel, pooled_cos, picks_ok, D["n"]))
    return {"worst_rel": worst, "pooled_rel": pooled_rel, "pooled_cos": pooled_cos, "min_cos": cos_min, "picks_agree": picks_ok,
            "n": D["n"]}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        cp = argparse.ArgumentParser(prog="row_ref.py check", description="compare an engine dump (STRATA_QDH_ROW_DUMP) with this reference")
        cp.add_argument("--dump", required=True, help="the dump file (<path> for the prompt, <path>.decode for the decode path)")
        cp.add_argument("--spec", required=True, help="the spec the engine ran")
        cp.add_argument("--quiet", action="store_true", help="no per-row lines, only the summary")
        cp.add_argument("--tol", type=float, default=None,
                        help="a bar on the worst per-row relative error: exit 1 when it is above this. Default: report only, exit 0")
        cp.add_argument("--state-dir", default="", help="baby step 27: the donor engine's state dump (donor_idx.bin + state_L<L>.bin)")
        cp.add_argument("--pos", default="", help="baby step 27: the host position of each dumped row, comma separated (default 0..n-1)")
        ca = cp.parse_args(sys.argv[2:])
        pos = [int(t) for t in ca.pos.split(",")] if ca.pos else None
        res = check_dump(ca.dump, ca.spec, ca.quiet, ca.state_dir, pos)
        if ca.tol is None:
            return 0
        verdict = res["worst_rel"] <= ca.tol
        print("%s: worst per-row relative error %.3e %s the bar %.3e" % ("PASS" if verdict else "FAIL", res["worst_rel"],
                                                                      "within" if verdict else "above", ca.tol))
        return 0 if verdict else 1
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?")
    ap.add_argument("--x", help=".npy host MoE input rows [n, H] (or [H])")
    ap.add_argument("--random", type=int, default=0, help="draw n rows of N(0,1) instead of --x")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--host-n-embd", type=int, default=0, help="H (default: the width of --x)")
    ap.add_argument("--routed", help=".npy host routed part [n, H] (with --host: the engine's row)")
    ap.add_argument("--host", help=".npy host bo rows [n, H]")
    ap.add_argument("--out", help="write the result to this .npy: bo + g*(y - routed) with --routed and --host, else the unweighted y")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if not a.spec:
        ap.error("give a spec file (or --selftest)")
    sp = load_spec(a.spec)
    if a.x:
        x = np.load(a.x, allow_pickle=False)
        H = a.host_n_embd or x.shape[-1]
    else:
        if a.random <= 0 or a.host_n_embd <= 0:
            ap.error("--random needs --host-n-embd H")
        H = a.host_n_embd
        x = np.random.default_rng(a.seed).standard_normal((a.random, H)).astype(np.float32)
    R = load_row(sp, H)
    print("layer %d -> donor layer %d expert %d, g = %g; rows %d, width %d" % (
        sp["host_layer"], sp["donor_layer"], sp["donor_expert"], sp["weight"], x.reshape(-1, H).shape[0], H))
    if a.routed and a.host:
        host = np.load(a.host, allow_pickle=False)
        out = apply_row(R, x, np.load(a.routed, allow_pickle=False), host)
        d = out - host
        print("bo' - bo: mean %.6g  rms %.6g  max|.| %.6g" % (float(d.mean()), float(np.sqrt((d ** 2).mean())), float(np.abs(d).max())))
    else:
        out = row_y(R, x) if R["g"] != 0.0 else np.zeros((x.reshape(-1, H).shape[0], H), dtype=np.float32)
        print("unweighted y: mean %.6g  rms %.6g  max|.| %.6g" % (float(out.mean()), float(np.sqrt((out ** 2).mean())),
                                                                 float(np.abs(out).max())))
    if a.out:
        np.save(a.out, out.astype(np.float32))
        print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
