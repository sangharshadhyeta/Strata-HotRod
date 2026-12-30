"""Reader for Strata session files, STRSESS format v1 (src/core/conversation_file.cpp).

File layout (little-endian, all counts u64):
  header   64 B : "STRSESS\x01", version u32 (=1), header_size u32 (=64), model u64, config u64,
                  payload_len u64, reserved u64 (=0) x2, hash u64 = session_hash64(bytes 0..55)
  payload       : geometry 18 x i64, layer_lo i64, layer_hi i64, cvec u64,
                  live checkpoint, u64 n_checkpoints, checkpoints..., u64 n_kv, kv layers...
  checkpoint    : vec<i32> ids, u64 n_imgs, n_imgs x (i64 start, u64 hash),
                  vec<u8> gdn, ple, tails, dead, block_pos, u64 used
  kv layer      : 7 x i64 (format, cells, heads, head_dim, page_size, pooled_rows, idx_dim),
                  then vec<u8> k, v, k_scale, v_scale, pooled
  trailer       : u64 payload hash (SessionHasher seed 0 over the payload), "STRSEND\x01"

K/V byte layout (identity pages, page_size 4):
  fp16 : [page][kv_head][4][head_dim] fp16, row = (page*H + h)*4 + cell%4
  int8 : same with int8 codes, plus scales [page][kv_head][4][head_dim/64] fp16 (one per 64 values)
  dequant: x = code * scale.  Format codes: 0 fp16, 1 int8, 2 Q4 (refused), 3 K8V4 (refused); +16 = rotated.
  Rotation (kv_rot): a 256-point Walsh-Hadamard per (cell, head), scale 1/16, its own inverse. Applied to K
  after RoPE and to V, so undo it with the same transform.
"""
import mmap
import os
import struct
import sys

import numpy as np

MAGIC = b"STRSESS\x01"
END_MARK = b"STRSEND\x01"
VERSION = 1
HEADER_BYTES = 64
TRAILER_BYTES = 16
MASK = (1 << 64) - 1
P1 = 0x9E3779B185EBCA87
P2 = 0xC2B2AE3D27D4EB4F
P3 = 0x165667B19E3779F9
P4 = 0x85EBCA77C2B2AE63
P5 = 0x27D4EB2F165667C5

GEOMETRY_NAMES = ("n_embd", "n_layers", "qsa_interval", "ssm_state_size", "ssm_k_heads", "ssm_v_heads",
                  "ssm_d_conv", "ssm_conv_channels", "ssm_value_dim", "n_head", "n_head_kv", "head_dim",
                  "idx_q_heads", "idx_key_dim", "hc", "hc_lr", "n_expert", "n_ff")

FMT_F16, FMT_INT8, FMT_Q4, FMT_HYBRID = 0, 1, 2, 3
FMT_ROTATED = 16
PAGE_SIZE = 4
KV_GROUP = 64
N_ROT = 64
FREQ_BASE_DEFAULT = 1e7   # engine default (qsa.hpp qsa_freq_base); the file does not store it


class SessionFileError(ValueError):
    pass


# ---------------------------------------------------------------- hash (SessionHasher, conversation_file.cpp)

def _rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & MASK


def _round1(acc, w):
    return (_rotl((acc + w * P2) & MASK, 31) * P1) & MASK


class SessionHasher:
    """64-bit hash with xxHash64-style rounds (not XXH64). Transcribed from the engine by reading it."""

    def __init__(self, seed=0):
        self._lane = [(seed + P1 + P2) & MASK, (seed + P2) & MASK, seed & MASK, (seed - P1) & MASK]
        self._pending = b""
        self._total = 0

    def update(self, data):
        buf = self._pending + bytes(data)
        self._total += len(data)
        full = len(buf) - len(buf) % 32
        l0, l1, l2, l3 = self._lane
        for off in range(0, full, 32):
            w0, w1, w2, w3 = struct.unpack_from("<4Q", buf, off)
            l0 = _round1(l0, w0)
            l1 = _round1(l1, w1)
            l2 = _round1(l2, w2)
            l3 = _round1(l3, w3)
        self._lane = [l0, l1, l2, l3]
        self._pending = buf[full:]

    def digest(self):
        l0, l1, l2, l3 = self._lane
        h = (_rotl(l0, 1) + _rotl(l1, 7) + _rotl(l2, 12) + _rotl(l3, 18)) & MASK
        for lane in (l0, l1, l2, l3):
            h ^= _round1(0, lane)
            h = (h * P1 + P4) & MASK
        h = (h + self._total) & MASK
        p = self._pending
        i = 0
        while i + 8 <= len(p):
            (w,) = struct.unpack_from("<Q", p, i)
            h ^= _round1(0, w)
            h = (_rotl(h, 27) * P1 + P4) & MASK
            i += 8
        while i < len(p):
            h ^= (p[i] * P5) & MASK
            h = (_rotl(h, 11) * P1) & MASK
            i += 1
        h ^= h >> 33
        h = (h * P2) & MASK
        h ^= h >> 29
        h = (h * P3) & MASK
        h ^= h >> 32
        return h


def session_hash64(data, seed=0):
    h = SessionHasher(seed)
    h.update(data)
    return h.digest()


# ---------------------------------------------------------------- Walsh-Hadamard and RoPE

def fwht256(x):
    """Orthonormal Walsh-Hadamard over the last axis (length 256); self-inverse. Matches kv_q4.hpp (1/16)."""
    x = np.asarray(x, dtype=np.float64)
    shape = x.shape
    n = shape[-1]
    if n != 256:
        raise ValueError("fwht256: last axis must be 256, got %d" % n)
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2).reshape(-1, n)
        h *= 2
    return (y / np.sqrt(n)).reshape(shape)


def rope_tables(positions, freq_base=FREQ_BASE_DEFAULT, n_rot=N_ROT):
    """cos/sin (len(positions), n_rot/2) float32, built in float64 like build_rope_table (rope.cu)."""
    half = n_rot // 2
    inv = np.power(float(freq_base), -2.0 * np.arange(half, dtype=np.float64) / float(n_rot))
    ang = np.asarray(positions, dtype=np.float64).reshape(-1, 1) * inv.reshape(1, half)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope_keys(x, positions, freq_base=FREQ_BASE_DEFAULT, n_rot=N_ROT):
    """Forward NEOX partial RoPE on x [n, heads, head_dim]: pairs (i, i+n_rot/2), first n_rot dims only.

    out[i]        = a*c - b*s,   out[i+h] = a*s + b*c,   a = x[i], b = x[i+h]   (rope.hpp rope_neox_pair)
    """
    x = np.asarray(x, dtype=np.float32)
    half = n_rot // 2
    c, s = rope_tables(positions, freq_base, n_rot)
    out = x.copy()
    a = x[..., :half]
    b = x[..., half:n_rot]
    c3 = c[:, None, :]
    s3 = s[:, None, :]
    out[..., :half] = a * c3 - b * s3
    out[..., half:n_rot] = a * s3 + b * c3
    return out


def unrope_keys(K, positions, freq_base=FREQ_BASE_DEFAULT, n_rot=N_ROT, rope_scaling=None):
    """Undo rope_keys: the inverse rotation (transpose), with the same float32 table.

    Convention: NEOX pairs (i, i+32) over the first 64 of 256 dims; position of row t is positions[t] (text tokens:
    the token index). Rope scaling (linear / YaRN) is not implemented: rope_scaling must be None.
    The file does not store freq_base: the caller supplies it (engine default 1e7).
    """
    if rope_scaling is not None:
        raise NotImplementedError("unrope_keys: rope scaling is not implemented (the artifact ships none)")
    K = np.asarray(K, dtype=np.float32)
    half = n_rot // 2
    c, s = rope_tables(positions, freq_base, n_rot)
    out = K.copy()
    a = K[..., :half]
    b = K[..., half:n_rot]
    c3 = c[:, None, :]
    s3 = s[:, None, :]
    out[..., :half] = a * c3 + b * s3
    out[..., half:n_rot] = -a * s3 + b * c3
    return out


# ---------------------------------------------------------------- payload reading

def _arr(buf, dtype):
    if len(buf) == 0:
        return np.zeros(0, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype)


class _Cursor:
    def __init__(self, buf):
        self.buf = buf
        self.at = 0

    def left(self):
        return len(self.buf) - self.at

    def take(self, n):
        if n < 0 or n > self.left():
            raise SessionFileError("payload ends early")
        out = self.buf[self.at:self.at + n]
        self.at += n
        return out

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def i64(self):
        return struct.unpack("<q", self.take(8))[0]

    def count(self, elem):
        n = self.u64()
        if elem and n > self.left() // elem:
            raise SessionFileError("element count %d exceeds the payload" % n)
        return n

    def vec_bytes(self):
        return self.take(self.count(1))

    def vec_i32(self):
        return self.take(4 * self.count(4))


def _read_checkpoint(cur):
    ids = _arr(cur.vec_i32(), "<i4").copy()
    imgs = [(cur.i64(), cur.u64()) for _ in range(cur.count(16))]
    gdn = cur.vec_bytes()
    ple = cur.vec_bytes()
    tails = cur.vec_bytes()
    dead = cur.vec_bytes()
    block_pos = cur.vec_bytes()
    used = cur.u64()
    return {"ids": ids, "imgs": imgs, "gdn": gdn, "ple": ple, "tails": tails, "dead": dead,
            "block_pos": block_pos, "used": used}


def _read_kv(cur):
    fmt, cells, heads, head_dim, page_size, pooled_rows, idx_dim = [cur.i64() for _ in range(7)]
    k = cur.vec_bytes()
    v = cur.vec_bytes()
    k_scale = cur.vec_bytes()
    v_scale = cur.vec_bytes()
    pooled = cur.vec_bytes()
    return {"format": fmt, "cells": cells, "heads": heads, "head_dim": head_dim, "page_size": page_size,
            "pooled_rows": pooled_rows, "idx_dim": idx_dim, "k": k, "v": v, "k_scale": k_scale,
            "v_scale": v_scale, "pooled": pooled}


def _is_qsa(layer, interval):
    return layer % interval == interval - 1


def _decode_kv(entry, n_tokens, geo, layer):
    fmt = entry["format"]
    if fmt < 0 or fmt & ~(FMT_ROTATED | 3):
        raise SessionFileError("layer %d: unknown K/V format %d" % (layer, fmt))
    base = fmt & 3
    rotated = bool(fmt & FMT_ROTATED)
    if base in (FMT_Q4, FMT_HYBRID):
        raise NotImplementedError("layer %d: K/V format %d (Q4_0 or K8V4) is not read by this reader" % (layer, fmt))
    heads, head_dim = entry["heads"], entry["head_dim"]
    if heads != geo["n_head_kv"] or head_dim != geo["head_dim"]:
        raise SessionFileError("layer %d: K/V heads/head_dim %d/%d differ from geometry" % (layer, heads, head_dim))
    if entry["page_size"] != PAGE_SIZE:
        raise SessionFileError("layer %d: page_size %d, expected %d" % (layer, entry["page_size"], PAGE_SIZE))
    cells = entry["cells"]
    if cells != ((n_tokens + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE:
        raise SessionFileError("layer %d: cells %d do not match %d tokens" % (layer, cells, n_tokens))
    pages = cells // PAGE_SIZE
    groups = head_dim // KV_GROUP
    if base == FMT_F16:
        if entry["k_scale"] or entry["v_scale"]:
            raise SessionFileError("layer %d: fp16 K/V carries scales" % layer)
        if len(entry["k"]) != cells * heads * head_dim * 2 or len(entry["v"]) != len(entry["k"]):
            raise SessionFileError("layer %d: fp16 K/V byte count mismatch" % layer)
        k_codes = _arr(entry["k"], "<f2").reshape(pages, heads, PAGE_SIZE, head_dim)
        v_codes = _arr(entry["v"], "<f2").reshape(pages, heads, PAGE_SIZE, head_dim)
        K = k_codes.transpose(0, 2, 1, 3).reshape(cells, heads, head_dim).astype(np.float32)
        V = v_codes.transpose(0, 2, 1, 3).reshape(cells, heads, head_dim).astype(np.float32)
    else:
        if len(entry["k"]) != cells * heads * head_dim or len(entry["v"]) != len(entry["k"]):
            raise SessionFileError("layer %d: int8 K/V byte count mismatch" % layer)
        if len(entry["k_scale"]) != cells * heads * groups * 2 or len(entry["v_scale"]) != len(entry["k_scale"]):
            raise SessionFileError("layer %d: int8 scale byte count mismatch" % layer)
        out = []
        for codes_b, scale_b in ((entry["k"], entry["k_scale"]), (entry["v"], entry["v_scale"])):
            codes = _arr(codes_b, np.int8).reshape(pages, heads, PAGE_SIZE, head_dim)
            scales = _arr(scale_b, "<f2").reshape(pages, heads, PAGE_SIZE, groups)
            codes = codes.transpose(0, 2, 1, 3).reshape(cells, heads, head_dim).astype(np.float32)
            scales = scales.transpose(0, 2, 1, 3).reshape(cells, heads, groups).astype(np.float32)
            out.append(codes * np.repeat(scales, KV_GROUP, axis=-1))
        K, V = out
    K = K[:n_tokens]
    V = V[:n_tokens]
    if rotated:
        if head_dim != 256:
            raise NotImplementedError("rotated K/V with head_dim %d is not supported" % head_dim)
        K = fwht256(K).astype(np.float32)
        V = fwht256(V).astype(np.float32)
    return K, V, fmt, rotated


def _read_payload(view, verify_hash):
    cur = _Cursor(view)
    geo_vals = [cur.i64() for _ in GEOMETRY_NAMES]
    geo = dict(zip(GEOMETRY_NAMES, geo_vals))
    lo = cur.i64()
    hi = cur.i64()
    cvec = cur.u64()
    if cvec > 1:
        raise SessionFileError("invalid cvec flag")
    live = _read_checkpoint(cur)
    checkpoints = [_read_checkpoint(cur) for _ in range(cur.count(72))]
    kv = [_read_kv(cur) for _ in range(cur.count(96))]
    if cur.left() != 0:
        raise SessionFileError("payload has %d unparsed bytes" % cur.left())
    return geo, lo, hi, cvec, live, checkpoints, kv


def read_session(path, verify=True):
    """Read a STRSESS v1 file. Returns a dict; K/V of every full-attention layer as float32 [n_tokens, 2, 256].

    verify=True checks the payload hash (reads the whole file once more; slow for 1 GB files in pure Python).
    """
    size = os.path.getsize(path)
    if size < HEADER_BYTES + TRAILER_BYTES:
        raise SessionFileError("size %d is below the minimum" % size)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm)
    h = bytes(view[:HEADER_BYTES])
    magic = h[:8]
    version, hsize = struct.unpack_from("<II", h, 8)
    model, config, payload_len, r0, r1, hh = struct.unpack_from("<6Q", h, 16)
    if magic != MAGIC:
        raise SessionFileError("not a Strata session file (magic)")
    if hh != session_hash64(h[:56]):
        raise SessionFileError("header checksum mismatch")
    if version != VERSION:
        raise SessionFileError("unsupported version %d" % version)
    if hsize != HEADER_BYTES or r0 or r1:
        raise SessionFileError("invalid header fields")
    if payload_len + HEADER_BYTES + TRAILER_BYTES != size:
        raise SessionFileError("size %d does not match header payload %d" % (size, payload_len))
    payload = view[HEADER_BYTES:HEADER_BYTES + payload_len]
    trailer = bytes(view[HEADER_BYTES + payload_len:size])
    if trailer[8:16] != END_MARK:
        raise SessionFileError("bad end marker")
    if verify:
        hasher = SessionHasher(0)
        for at in range(0, payload_len, 1 << 24):
            hasher.update(payload[at:at + (1 << 24)])
        if struct.unpack("<Q", trailer[:8])[0] != hasher.digest():
            raise SessionFileError("payload checksum mismatch")

    geo, lo, hi, cvec, live, checkpoints, kv = _read_payload(payload, verify)
    interval = geo["qsa_interval"]
    qsa_layers = [l for l in range(lo, hi) if _is_qsa(l, interval)]
    gdn_layers = [l for l in range(lo, hi) if not _is_qsa(l, interval)]
    if len(kv) not in (len(qsa_layers), len(qsa_layers) + 1):
        raise SessionFileError("%d K/V layers for %d full-attention layers" % (len(kv), len(qsa_layers)))
    draft_present = len(kv) == len(qsa_layers) + 1
    n_tokens = len(live["ids"])

    full = {}
    for j, layer in enumerate(qsa_layers):
        K, V, fmt, rotated = _decode_kv(kv[j], n_tokens, geo, layer)
        pooled = None
        if kv[j]["pooled_rows"] > 0:
            pooled = _arr(kv[j]["pooled"], "<f4").reshape(kv[j]["pooled_rows"], kv[j]["idx_dim"]).copy()
        full[layer] = {"K": K, "V": V, "kv_format": fmt, "rotated": rotated, "pooled": pooled}

    s_floats = geo["ssm_state_size"] * geo["ssm_v_heads"] * geo["ssm_state_size"]
    c_floats = geo["ssm_conv_channels"] * (geo["ssm_d_conv"] - 1)
    per = (s_floats + c_floats) * 4
    blob = live["gdn"]
    if len(gdn_layers) and len(blob) != len(gdn_layers) * per:
        raise SessionFileError("gdn blob is %d bytes, expected %d x %d" % (len(blob), len(gdn_layers), per))
    if not len(gdn_layers) and len(blob):
        raise SessionFileError("gdn blob present with no GDN layers in range")
    rows = _arr(blob, "<f4").reshape(len(gdn_layers), s_floats + c_floats)
    gdn = {"layers": gdn_layers,
           "state": rows[:, :s_floats].copy(),
           "conv": rows[:, s_floats:].copy(),
           "state_floats_per_layer": s_floats,
           "conv_floats_per_layer": c_floats}

    warnings = []
    if live["imgs"]:
        warnings.append("conversation has images: RoPE positions may use mrope; unrope_keys assumes text positions")
    if draft_present:
        warnings.append("draft (MTP) K/V layer present; not decoded by this reader")

    return {
        "header": {"version": version, "model": model, "config": config, "payload_bytes": payload_len},
        "geometry": geo,
        "layer_range": (lo, hi),
        "cvec": bool(cvec),
        "token_ids": live["ids"],
        "n_tokens": n_tokens,
        "image_keys": live["imgs"],
        "full_attention": full,
        "full_attention_layers": qsa_layers,
        "draft_kv_present": draft_present,
        "gdn": gdn,
        "checkpoints": [{"n_tokens": len(c["ids"]), "used": c["used"], "gdn_bytes": len(c["gdn"])}
                        for c in checkpoints],
        "rope_freq_base_default": FREQ_BASE_DEFAULT,
        "warnings": warnings,
    }


def _summary(path):
    r = read_session(path)
    g = r["geometry"]
    lines = ["file: %s" % path,
             "tokens: %d  layers: %s  draft_kv: %s" % (r["n_tokens"], r["full_attention_layers"],
                                                       r["draft_kv_present"]),
             "geometry: n_layers=%d qsa_interval=%d head_dim=%d n_head_kv=%d" % (
                 g["n_layers"], g["qsa_interval"], g["head_dim"], g["n_head_kv"])]
    for layer, d in r["full_attention"].items():
        lines.append("  layer %d: K %s V %s format %d rotated %s" % (layer, d["K"].shape, d["V"].shape,
                                                                   d["kv_format"], d["rotated"]))
    lines.append("gdn: %d layers, state %s conv %s (float32)" % (len(r["gdn"]["layers"]),
                                                                r["gdn"]["state"].shape, r["gdn"]["conv"].shape))
    for w in r["warnings"]:
        lines.append("warning: " + w)
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: strsess.py FILE")
    print(_summary(sys.argv[1]))
