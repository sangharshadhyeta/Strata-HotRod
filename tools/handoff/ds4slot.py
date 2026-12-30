#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ds4slot.py - reader (and a round-trip writer) for the DeepSeek engine's saved conversation slot, format "DS4SLOT1".

=====================================================================================================================
README
=====================================================================================================================
WHAT IT READS
  A slot .bin exactly as Model::slot_save writes it. ds4_main.cpp:716-722 writes the buffer unchanged to
  <slot dir>/slot-<stamp>-<seq>.bin. The .meta file beside it is a separate "DS4META2" file (ds4_slotmeta.hpp) and is
  NOT read here.

SOURCES USED (all under /home/Projects/hotrod/Strata-ds/)
  src/dsv41/ds4_model.cu
    10005        kSlotMagic = "DS4SLOT1" little endian (0x31544f4c53345344)
    10010-10016  slot_bytes (the size of the stream)
    10018-10122  slot_save (the stream, section by section)
    10141-10342  slot_load (the same stream read back; checks listed in the code)
    10344-10363  slot_identity (the identity string)
    6283-6285    win_rb = kv_row_bytes(kKvFp8, hd), ckv_rb = kv_row_bytes(kKvFp4, hd), ik_rb = kv_row_bytes(kKvFp4p, ix_hd)
    3781-3847    L.resize(nl + n_mtp): trunk layers first, then DSpark 'mtp' blocks (il >= nl); l.ratio = ratios[il];
                 srcs built in ascending il for trunk kv_src layers (3822-3833); ratio>0 layers take the latest source
                 (3835-3843)
    822          n_mtp = ratios.size() - nl when a DSpark drafter is present
    804-806      sliding_window (win) and index_head_dim (ix_hd) read from the pack config
    7970         c_kv / c_score allocated only when ratio > 1
    4054-4059    ik of a source is non-null only where an index layer (ix_src, ratio > 0) names it
    4127-4150    ik allocation per device
    1032-1150    struct Layer / struct Src;  1420-1438  Slot (Check, kChecks = 4)
    15406-15446  row placement: group g_first = p0 / R; finish(..., pos = g*R, pos_step = R)
  src/dsv41/ds4_kernels.cuh 22-33   row formats: kKvFp8 528 B (d=512), kKvFp4 288 B (d=512), kKvFp4p 80 B (ix_hd=128)
  src/dsv41/ds4_kernels.cu
    93-132       fp8_rt (E4M3 rounding), e2m1_rt (E2M1 thresholds), e2m1_code, e4m3_code, e2m1_val14, ue8m0_val
    145-251      finish: the packing (nibble order, group sizes, scale bytes) for quant 1 / 2 / 3
    786-822      compress_kernel: slot = pos % ratio; a group pools when (pos+1) % ratio == 0
    879-883      index-key decode (kKvFp4p)
    1179-1195    unpack32: kKvFp4 decode (E2M1 x E4M3 scale per 16; the 256 scale bytes come after the codes)
    1512-1520    ring_to_ext: window decode (E4M3 x UE8M0 per 32); ring row = position % n
    1525-1547    ext_to_ring: window encode and the row index (p0 + t) % n
    3018         index kernel requires ix_hd == 128
  src/dsv41/ds4_numerics.cuh 29-63  e4m3_value (decode) and e4m3_round (encode) - the HIP branch is plain arithmetic
  docs/DEEPSEEK41.md 100-112, docs/KV-GROW-ds.md 72-74 (128-row ring, the 528/288/80 B rows), docs/ROLLBACK-ds.md 38

BYTE LAYOUT (little endian; every count is a u64 unless said otherwise)
  u64 magic = "DS4SLOT1"
  u64 il, identity bytes (ASCII, "strata-ds4-session-3 engine=.. mtp=.. dim=.. hd=.. win=.. ratios=r0,r1,.. kv=..,
      ix=.., <file>:<size> ...")
  u64 P (tokens fed), int32 tokens[P]
  for each layer i = 0 .. L-1  (L = nl + mtp; nl = trunk layers):
      u64 wb (= win * 528), window ring: win rows of 528 B (kKvFp8)
      u64 cn (= ratio * 512 when ratio > 1, else 0), then if cn:
          float32 c_kv[ratio, 512] (partial group, slot-major), float32 c_score[ratio, 512]
  for each KV source j, in ascending trunk layer id of the kv_source_layer_ids list:
      u64 rows (= P // ratio of that source); if rows > 0:
          rows * 288 B ckv (kKvFp4), then rows * ik_rb B ik (kKvFp4p; zeros where the source has no index keys)
  u64 nc (0..4), per checkpoint: u64 role, u64 pos, then per layer i: window ring bytes (win * 528) and, if the
      layer has a compressor (ratio > 1): float32 c_kv[ratio, 512], float32 c_score[ratio, 512]
  u64 magic = "DS4SLOT1"

FORMATS (decode rules taken from the kernels; see the source references above)
  kKvFp8 (window ring, 528 B, d = 512):  bytes 0..511 = E4M3 codes (OCP "fn": bias 7, max 448, no inf, S.1111.111 NaN).
          bytes 512..527 = one UE8M0 byte per 32 values: scale = 2^(b - 127); b = 0 -> 0.  value = E4M3(code) * scale.
  kKvFp4 (compressed KV, 288 B, d = 512): bytes 0..255 = E2M1 codes, two per byte, element 2i in the LOW nibble of byte i
          and element 2i+1 in the HIGH nibble. bytes 256..287 = one E4M3 scale per 16 values. value = E2M1 * E4M3 scale.
  kKvFp4p (index keys, 80 B, ix_hd = 128): bytes 0..63 = E2M1 codes (same nibble order); bytes 64..67 = one UE8M0 per 32.
          value = E2M1 * 2^(b - 127).  bytes 68..79 are padding (zero).
  E2M1 magnitudes by code & 7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign (code 8 = -0).

WHAT EACH ROW REFERS TO (the reader returns these as arrays; all are token indices, -1 = none)
  Window ring: ring row i holds the token p with p % win == i and P - win <= p < P (p >= 0).
      The reader returns win_rows in ring-index order, and win_pos[i] = p (or -1).  (ring positions: ext_to_ring /
      ring_to_ext, ds4_kernels.cu:1512-1547.)
  Compressor partial group: slot s holds the latest token t < P with t % ratio == s (or -1 if none).  The reader returns
      c_pos[s] = t.  Note: the partial group is also the full last group when P % ratio == 0 (not reset).
  KV source rows: row r = group r, covering tokens [r*R, (r+1)*R). It was pooled when token (r+1)*R - 1 was fed.
      Its stored RoPE angle is at position r*R (ds4_model.cu:15502-15503, 15440-15441). The reader returns
      row_first_token = r*R, row_last_token = (r+1)*R - 1, rope_pos = r*R.  The values are returned AS STORED (post-RoPE
      in the rope dims); nothing is un-rotated.
  Ratio per layer: the reader takes it from the identity's ratios list (ds4_model.cu:3812); cn must equal ratio*512
      when ratio > 1 and 0 otherwise (checked).  Each KV source's ratio = ratios[its layer].

READER API
  read_slot(path, *, ix_hd=128, n_layers=None, include_checkpoints=True) -> dict with:
      'identity' (str), 'identity_fields' (dict: engine, mtp, dim, hd, win, ratios, kv_src, ix_src, files),
      'pos' (int), 'tokens' (int32 array), 'hd', 'win', 'ix_hd', 'n_layers', 'n_trunk', 'warnings' (list of str),
      'layers' (list, index il):  {'index', 'name' ('layers.N.' or 'mtp.K.'), 'is_mtp', 'ratio', 'win_rows' float32[win,512],
                                   'win_pos' int64[win], 'c_kv' float32[R,512] | None, 'c_score' | None, 'c_pos' int64[R] | None}
      'sources' (list, in source order): {'index', 'layer', 'ratio', 'rows', 'ckv' float32[rows,512],
                                          'ik' float32[rows,ix_hd] | None, 'ik_present' bool,
                                          'row_first_token', 'row_last_token', 'rope_pos' (int64[rows] each)}
      'checkpoints' (list): {'role', 'pos', 'layers': [{'win_rows', 'c_kv', 'c_score'} ...]}  (empty if
                             include_checkpoints=False; the bytes are still checked)
  Errors raise SlotError (a ValueError).

WRITER API (round-trip test tool)
  write_slot(path, *, identity, tokens, layers, sources, checkpoints=(), ix_hd=128) - takes float values, quantises
  them with the kernels' rules (window FP8 per 32 with a power-of-two scale; KV FP4 per 16 with an E4M3 scale; index keys
  FP4 per 32 with a power-of-two scale), and writes the byte layout above. Sources with no index keys write zeros.

UNVERIFIED (not verified against a live slot file: no engine run, no GPU, no build was permitted)
  U1  Number of layer records = len(ratios). Verified only where a DSpark drafter is present (n_mtp = ratios - nl,
      ds4_model.cu:822). With no drafter, slot_save writes L.size() = nl records and nl is not stored in the identity:
      not verified. Pass n_layers= to override. A wrong count usually raises (the record checks fail); not tested.
  U2  ix_hd (index_head_dim) is not in the identity string. Default 128 (the index kernel requires 128,
      ds4_kernels.cu:3018); the pack's value is read at ds4_model.cu:806 and was not checked.
  U3  Index-key presence rule. Derived from ds4_model.cu:4054-4059 and 4127-4150: a source has real index keys iff an
      index layer with ratio > 0 (ix_src) has it as its latest source. Otherwise slot_save writes zeros (10083-10095).
      Not verified: ik allocated on a device other than the source's device would be written as zeros while the reader
      expects data. A mismatch is reported in 'warnings', not raised.
  U4  Source order and ratio: ascending trunk layer id (ds4_model.cu:3822-3833). Read from the code only.
  U5  Window ring positions assume the saved pos equals the next window's p0 (ds4_kernels.cu:1513-1519, 1531). Not
      verified that rows of positions < 0 are zero at save time (initial memset / reset paths: ds4_model.cu:9792, 4692).
  U6  Partial-group slot -> token mapping is derived from compress_kernel (ds4_kernels.cu:793-797) only. Not verified
      what the slot holds before its first write (the reader returns -1 for it).
  U7  That the stored KV rows are at RoPE position r*ratio (from ds4_model.cu:15502-15503 and finish, 171-172). Not
      verified against a live row.
  U8  E4M3 decode uses the HIP branch of e4m3_value (ds4_numerics.cuh:30-42). The CUDA branch uses
      __nv_cvt_fp8_to_halfraw; equality of the two was not verified (no CUDA run permitted).
  U9  The writer's E4M3 rounding is the HIP branch of e4m3_round (ds4_numerics.cuh:45-63). The CUDA branch
      (__nv_cvt_float_to_fp8, SATFINITE) was not checked for tie behaviour. The writer is a test tool only.
  U10 UE8M0 byte 0 -> 0.0 and byte 255 -> inf follow from the bit construction (ds4_kernels.cuh / ds4_kernels.cu:132,
      "b << 23"). 255 is not verified against any written slot.
  U11 Checkpoint roles: their meaning (ds4_model.hpp:1423-1434) is not decoded here; only role < 4 and pos <= P are
      checked.
  U12 Tokens are int32 in host byte order; this reader assumes little endian (x86/ARM Linux).
  U13 The identity string is taken verbatim (its "engine=" value is not checked against any version).
  U14 Padding bytes of each row (528/288/80 vs the used bytes) are assumed zero; they are not checked.
  U15 Text only: pictures and Engram ids are not in the slot (ds4_model.cu:10003, 10032-10035); ctoks are rebuilt on
      load (10334-10336) and are not returned.
  U16 Not verified against any real .bin: every test in this file uses synthetic data made by write_slot.
  U17 ratio == 1 sources (rows = P) are handled by the generic code; whether the engine produces them was not checked.
  U18 Memory: the whole file is read through a memmap, but decoded float32 arrays are full size (about 2 KB per KV row
      and 2 KB per window row). A 262K-token slot decodes to hundreds of MB; read in pieces if needed.
=====================================================================================================================
"""

import math
import os
import struct
import sys
import tempfile

import numpy as np

MAGIC = b"DS4SLOT1"
MAGIC_U64 = struct.unpack("<Q", MAGIC)[0]          # 0x31544f4c53345344
HEAD = "strata-ds4-session-3"
HD = 512                                           # head_dim the decoders assume (read from the identity and checked)
MAX_CHECKS = 4                                     # Slot::kChecks (ds4_model.cu:1428)


class SlotError(ValueError):
    pass


# ---------------------------------------------------------------- row sizes (ds4_kernels.cuh:29-33)
def kv_row_bytes(fmt, d):
    if fmt == "fp8":    # kKvFp8
        return (d + d // 32 + 15) // 16 * 16
    if fmt == "fp4":    # kKvFp4
        return (d // 2 + d // 16 + 15) // 16 * 16
    if fmt == "fp4p":   # kKvFp4p
        return (d // 2 + d // 32 + 15) // 16 * 16
    raise ValueError(fmt)


# ---------------------------------------------------------------- scalar tables and element decoders
E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e4m3_to_f32(codes):
    """E4M3 ('fn') codes -> float32. ds4_numerics.cuh:30-42 (HIP branch)."""
    c = np.asarray(codes, dtype=np.uint8).astype(np.int32)
    e = (c >> 3) & 15
    m = c & 7
    normal = (1.0 + m / 8.0) * np.power(2.0, e - 7.0)
    sub = m * (2.0 ** -9)
    v = np.where(e == 0, sub, normal)
    v = np.where((e == 15) & (m == 7), np.nan, v)
    sign = np.where((c & 0x80) != 0, -1.0, 1.0)
    return (sign * v).astype(np.float32)


def ue8m0_to_f32(b):
    """UE8M0 byte -> float32 2^(b-127) by building the float bits (ds4_kernels.cu:132: __uint_as_float(b << 23))."""
    b = np.ascontiguousarray(np.asarray(b, dtype=np.uint8).astype(np.uint32))
    return (b << np.uint32(23)).view(np.float32)


def e2m1_to_f32(codes):
    """E2M1 codes (low 4 bits used) -> float32. Magnitude table by code & 7; bit 3 = sign (code 8 = -0)."""
    c = np.asarray(codes, dtype=np.uint8).astype(np.int32)
    mag = E2M1_MAG[c & 7]
    return np.where((c & 8) != 0, -mag, mag).astype(np.float32)


# ---------------------------------------------------------------- row decoders (vectorised over rows)
def decode_fp8_rows(rows, d=HD):
    """rows: uint8 [n, kv_row_bytes('fp8', d)] -> float32 [n, d]  (ring_to_ext, ds4_kernels.cu:1513-1520)."""
    n = rows.shape[0]
    codes = rows[:, :d]
    scales = ue8m0_to_f32(rows[:, d:d + d // 32])
    return (e4m3_to_f32(codes) * np.repeat(scales, 32, axis=1)).reshape(n, d).astype(np.float32)


def decode_fp4_rows(rows, d=HD):
    """rows: uint8 [n, 288] -> float32 [n, d]  (unpack32, ds4_kernels.cu:1179-1195)."""
    n = rows.shape[0]
    codes = rows[:, : d // 2]
    out = np.empty((n, d), dtype=np.float32)
    out[:, 0::2] = e2m1_to_f32(codes & 0x0F)     # element 2i  = low nibble of byte i
    out[:, 1::2] = e2m1_to_f32(codes >> 4)       # element 2i+1 = high nibble of byte i
    scales = e4m3_to_f32(rows[:, d // 2: d // 2 + d // 16])
    return (out * np.repeat(scales, 16, axis=1)).astype(np.float32)


def decode_fp4p_rows(rows, d):
    """rows: uint8 [n, kv_row_bytes('fp4p', d)] -> float32 [n, d]  (index keys; ds4_kernels.cu:879-883)."""
    n = rows.shape[0]
    codes = rows[:, : d // 2]
    out = np.empty((n, d), dtype=np.float32)
    out[:, 0::2] = e2m1_to_f32(codes & 0x0F)
    out[:, 1::2] = e2m1_to_f32(codes >> 4)
    scales = ue8m0_to_f32(rows[:, d // 2: d // 2 + d // 32])
    return (out * np.repeat(scales, 32, axis=1)).astype(np.float32)


# ---------------------------------------------------------------- encoders (for write_slot and the self-test)
_E4M3_POS = None


def _e4m3_pos_table():
    global _E4M3_POS
    if _E4M3_POS is None:
        _E4M3_POS = e4m3_to_f32(np.arange(127, dtype=np.uint8)).astype(np.float64)   # codes 0..126, ascending
    return _E4M3_POS


def e4m3_round(v):
    """Round to the nearest E4M3 value, ties to even, saturate at +-448 (ds4_numerics.cuh:45-63, HIP branch)."""
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    mant, ex = np.frexp(a)              # a = mant * 2^ex, mant in [0.5, 1): binade = ex - 1
    e = ex - 1
    step = np.where(e < -6, 2.0 ** -9, np.ldexp(1.0, e - 3))
    with np.errstate(invalid="ignore"):
        r = np.rint(a / step) * step
    r = np.where(a == 0, 0.0, r)
    r = np.minimum(r, 448.0)
    return np.copysign(r, v)


def e4m3_encode(q):
    """Exact E4M3 codes of values that are E4M3 values already (e4m3_round output). -0 keeps its sign bit."""
    q = np.asarray(q, dtype=np.float64)
    tab = _e4m3_pos_table()
    a = np.abs(q)
    idx = np.clip(np.searchsorted(tab, a), 0, len(tab) - 1)
    if not np.all(tab[idx] == a):
        raise SlotError("e4m3_encode: a value is not an E4M3 value (round it first)")
    sign = np.signbit(q).astype(np.uint8) << 7
    return (idx.astype(np.uint8) | sign).astype(np.uint8)


def e2m1_round(v):
    """Nearest E2M1 value, the thresholds of ds4_kernels.cu:95-107 (copysign keeps -0)."""
    v = np.asarray(v, dtype=np.float32)
    a = np.abs(v)
    r = np.select(
        [a <= 0.25, a < 0.75, a <= 1.25, a < 1.75, a <= 2.5, a < 3.5, a <= 5.0],
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
        default=6.0,
    ).astype(np.float32)
    return np.copysign(r, v)


def e2m1_code(q):
    """E2M1 code of an E2M1 value (ds4_kernels.cu:111-115): magnitude index 0..7 | sign << 3."""
    q = np.asarray(q, dtype=np.float32)
    a = np.abs(q)
    m = np.where(a <= 1.5, (a * 2.0).astype(np.int32),
                 np.where(a <= 2.0, 4, np.where(a <= 3.0, 5, np.where(a <= 4.0, 6, 7))))
    return (m | (np.signbit(q).astype(np.int32) << 3)).astype(np.uint8)


def _pow2_exp_ceil(x):
    """e with 2^e = 2^ceil(log2 x) for x > 0 (ds4_kernels.cu:71-75, pow2_ceil)."""
    mant, ex = np.frexp(np.asarray(x, dtype=np.float64))
    return np.where(mant == 0.5, ex - 1, ex).astype(np.int32)


def quant_fp8_rows(x):
    """float [n, 512] -> packed kKvFp8 rows [n, 528]: E4M3 codes, UE8M0 per 32 (finish quant 1, ds4_kernels.cu:219-240)."""
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    g = x.reshape(n, d // 32, 32)
    a = np.abs(g).max(axis=2)
    xa = np.maximum(a, np.float32(1e-4)) * (np.float32(1.0) / np.float32(448.0))
    e = _pow2_exp_ceil(xa.astype(np.float64))
    s = np.ldexp(1.0, e)
    q = e4m3_round(np.clip(g.astype(np.float64) / s[..., None], -448.0, 448.0))
    codes = e4m3_encode(q).reshape(n, d)
    scales = (e + 127).astype(np.uint8)
    return np.concatenate([codes, scales], axis=1)


def quant_fp4_rows(x):
    """float [n, 512] -> packed kKvFp4 rows [n, 288]: E2M1 codes, E4M3 scale per 16 (finish quant 2, ds4_kernels.cu:222-240)."""
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    g = x.reshape(n, d // 16, 16)
    a = np.abs(g).max(axis=2)
    s = e4m3_round((np.maximum(a, np.float32(6.0 * 0.001953125)) / np.float32(6.0)).astype(np.float64))
    s32 = s.astype(np.float32)
    q = e2m1_round(np.clip(g / s32[..., None], -6.0, 6.0))
    codes = e2m1_code(q).reshape(n, d)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    scales = e4m3_encode(s)
    return np.concatenate([packed, scales], axis=1)


def quant_fp4p_rows(x):
    """float [n, ix_hd] -> packed kKvFp4p rows: E2M1 codes, UE8M0 per 32 (finish quant 3, ds4_kernels.cu:222-240)."""
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    g = x.reshape(n, d // 32, 32)
    a = np.abs(g).max(axis=2)
    xa = np.maximum(a, np.float32(6.0 * 1.1754943508222875e-38)) * np.float32(1.0 / 6.0)
    e = _pow2_exp_ceil(xa.astype(np.float64))
    s32 = np.ldexp(1.0, e).astype(np.float32)
    q = e2m1_round(np.clip(g / s32[..., None], -6.0, 6.0))
    codes = e2m1_code(q).reshape(n, d)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    scales = (e + 127).astype(np.uint8)
    body = np.concatenate([packed, scales], axis=1)
    pad = kv_row_bytes("fp4p", d) - body.shape[1]
    return np.concatenate([body, np.zeros((n, pad), dtype=np.uint8)], axis=1)


# ---------------------------------------------------------------- identity and positions
def parse_identity(identity):
    """'strata-ds4-session-3 engine=.. mtp=.. dim=.. hd=.. win=.. ratios=a,b, kv=.., ix=.., name:size ...' (ds4_model.cu:10344-10363)."""
    parts = identity.split(" ")
    if not parts or parts[0] != HEAD:
        raise SlotError("identity does not start with %r: %r" % (HEAD, identity[:60]))
    kv, files = {}, {}
    for p in parts[1:]:
        if p == "":
            continue
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k] = v
        elif ":" in p:
            k, v = p.rsplit(":", 1)
            files[k] = v
        else:
            raise SlotError("identity field not understood: %r" % p)

    def ints(s):
        return [int(x) for x in s.split(",") if x != ""]

    try:
        return {
            "engine": kv.get("engine"),
            "mtp": int(kv["mtp"]),
            "dim": int(kv["dim"]),
            "hd": int(kv["hd"]),
            "win": int(kv["win"]),
            "ratios": ints(kv["ratios"]),
            "kv_src": ints(kv["kv"]),
            "ix_src": ints(kv["ix"]),
            "files": files,
        }
    except KeyError as ex:
        raise SlotError("identity lacks field %s" % ex)


def ring_positions(P, n):
    """win_pos[i]: the token p with p % n == i and P - n <= p < P, or -1 (ring_to_ext, ds4_kernels.cu:1513-1519)."""
    i = np.arange(n, dtype=np.int64)
    last = P - 1
    p = last - ((last - i) % n)
    return np.where(p >= 0, p, -1).astype(np.int64)


def group_positions(P, R):
    """c_pos[s]: the latest token t < P with t % R == s, or -1 (compress_kernel slot = pos % ratio, ds4_kernels.cu:793)."""
    s = np.arange(R, dtype=np.int64)
    last = P - 1
    t = last - ((last - s) % R)
    return np.where(t >= 0, t, -1).astype(np.int64)


# ---------------------------------------------------------------- reader
class _Cursor:
    def __init__(self, buf):
        self.buf = buf
        self.o = 0
        self.size = len(buf)

    def take(self, n, what):
        if n < 0 or self.o + n > self.size:
            raise SlotError("the slot is cut short at %s (need %d bytes at %d, file has %d)" % (what, n, self.o, self.size))
        b = self.buf[self.o: self.o + n]
        self.o += n
        return b

    def u64(self, what):
        return struct.unpack("<Q", bytes(self.take(8, what)))[0]


def read_slot(path, *, ix_hd=128, n_layers=None, include_checkpoints=True):
    """Parse a DS4SLOT1 .bin. See the README at the top of this file for the layout and the row conventions."""
    size = os.path.getsize(path)
    if size < 24:
        raise SlotError("file too short to be a slot (%d bytes)" % size)
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    cur = _Cursor(buf)
    warnings = []

    if cur.u64("magic") != MAGIC_U64:
        raise SlotError("not a DS4SLOT1 file (bad magic)")
    il_len = cur.u64("identity length")
    if il_len == 0 or il_len > (1 << 20):
        raise SlotError("identity length %d not covered" % il_len)
    identity = bytes(cur.take(il_len, "identity")).decode("utf-8")
    fields = parse_identity(identity)
    if fields["hd"] != HD:
        raise SlotError("head_dim %d: these decoders are for 512" % fields["hd"])
    win = fields["win"]
    if win <= 0:
        raise SlotError("window of %d rows" % win)
    ratios = fields["ratios"]
    L = len(ratios) if n_layers is None else int(n_layers)     # U1
    if L > len(ratios) or L <= fields["mtp"]:
        raise SlotError("layer count %d does not fit ratios (%d) and mtp (%d)" % (L, len(ratios), fields["mtp"]))
    nl = L - fields["mtp"]                                        # trunk layers
    ik_bytes = kv_row_bytes("fp4p", ix_hd)
    fp8_row = kv_row_bytes("fp8", HD)
    fp4_row = kv_row_bytes("fp4", HD)

    P = cur.u64("token count")
    if P <= 0:
        raise SlotError("no conversation (position %d)" % P)
    tokens = np.frombuffer(bytes(cur.take(4 * P, "tokens")), dtype="<i4").astype(np.int32)

    # index keys: which sources have real ones (U3)
    trunk_kv = sorted(k for k in fields["kv_src"] if 0 <= k < nl)
    ik_present = [False] * len(trunk_kv)
    for i in sorted(fields["ix_src"]):
        if i < 0 or i >= nl or ratios[i] <= 0:
            continue
        cands = [j for j, k in enumerate(trunk_kv) if k <= i]
        if not cands:
            raise SlotError("index layer %d has no KV source before it" % i)
        ik_present[cands[-1]] = True

    layers = []
    for il in range(L):
        is_mtp = il >= nl
        R = ratios[il]
        name = ("mtp.%d." % (il - nl)) if is_mtp else ("layers.%d." % il)
        wb = cur.u64("window ring size of " + name)
        if wb != win * fp8_row:
            raise SlotError("%swindow ring of %d bytes, expected %d" % (name, wb, win * fp8_row))
        ring = np.asarray(cur.take(wb, name + "window ring")).reshape(win, fp8_row)
        win_rows = decode_fp8_rows(np.array(ring))
        cn = cur.u64("compressor size of " + name)
        expect = R * HD if R > 1 else 0
        # REVIEW FIX (18 Dec, real file): a layer with ratio > 1 that is not a KV source has NO compressor (cn == 0) and reuses the
        # last source's rows; slot_save writes cn = l.c_kv ? ratio*hd : 0.  So both 0 and ratio*hd are valid for ratio > 1.
        if cn not in (0, expect):
            raise SlotError("%scompressor group of %d floats, expected 0 or %d (ratio %d)" % (name, cn, expect, R))
        c_kv = c_sc = c_pos = None
        if cn:
            c_kv = np.frombuffer(bytes(cur.take(cn * 4, name + "c_kv")), dtype="<f4").reshape(R, HD).astype(np.float32)
            c_sc = np.frombuffer(bytes(cur.take(cn * 4, name + "c_score")), dtype="<f4").reshape(R, HD).astype(np.float32)
            c_pos = group_positions(P, R)
        layers.append({
            "index": il, "name": name, "is_mtp": is_mtp, "ratio": R,
            "win_rows": win_rows, "win_pos": ring_positions(P, win),
            "c_kv": c_kv, "c_score": c_sc, "c_pos": c_pos,
        })

    sources = []
    for j, il in enumerate(trunk_kv):
        R = ratios[il]
        Rr = max(1, R)
        rows = cur.u64("rows of source %d" % j)
        if rows != P // Rr:
            raise SlotError("source %d (layer %d) holds %d rows, expected P // ratio = %d" % (j, il, rows, P // Rr))
        r = np.arange(rows, dtype=np.int64)
        ik = None
        if rows == 0:
            ckv = np.zeros((0, HD), dtype=np.float32)
            if ik_present[j]:
                ik = np.zeros((0, ix_hd), dtype=np.float32)
        else:
            ckv_b = np.array(cur.take(rows * fp4_row, "ckv of source %d" % j)).reshape(rows, fp4_row)
            ik_b = np.array(cur.take(rows * ik_bytes, "index keys of source %d" % j)).reshape(rows, ik_bytes)
            ckv = decode_fp4_rows(ckv_b)
            if ik_present[j]:
                ik = decode_fp4p_rows(ik_b, ix_hd)
            elif np.any(ik_b):
                warnings.append("source %d (layer %d): index-key bytes are not zero but no index layer names it (U3)" % (j, il))
        sources.append({
            "index": j, "layer": il, "ratio": R, "rows": rows, "ckv": ckv, "ik": ik, "ik_present": ik_present[j],
            "row_first_token": r * Rr, "row_last_token": (r + 1) * Rr - 1, "rope_pos": r * Rr,
        })

    nc = cur.u64("checkpoint count")
    if nc > MAX_CHECKS:
        raise SlotError("%d checkpoints, the engine keeps %d" % (nc, MAX_CHECKS))
    checkpoints = []
    seen_roles = set()
    for _ in range(nc):
        role = cur.u64("checkpoint role")
        cp = cur.u64("checkpoint position")
        if role >= MAX_CHECKS or role in seen_roles or cp == 0 or cp > P:
            raise SlotError("checkpoint role %d pos %d is damaged (P = %d)" % (role, cp, P))
        seen_roles.add(role)
        ck_layers = []
        for il in range(L):
            R = ratios[il]
            wb = win * fp8_row
            ring = np.asarray(cur.take(wb, "checkpoint ring of layer %d" % il)).reshape(win, fp8_row)
            entry = {"win_rows": decode_fp8_rows(np.array(ring)) if include_checkpoints else None,
                     "c_kv": None, "c_score": None}
            if layers[il]["c_kv"] is not None:      # REVIEW FIX: slot_save writes a checkpoint's groups only where l.c_kv exists
                nb = R * HD * 4
                kv_raw = cur.take(nb, "checkpoint c_kv of layer %d" % il)
                sc_raw = cur.take(nb, "checkpoint c_score of layer %d" % il)
                if include_checkpoints:
                    entry["c_kv"] = np.frombuffer(bytes(kv_raw), dtype="<f4").reshape(R, HD).astype(np.float32)
                    entry["c_score"] = np.frombuffer(bytes(sc_raw), dtype="<f4").reshape(R, HD).astype(np.float32)
            ck_layers.append(entry)
        checkpoints.append({"role": role, "pos": cp, "layers": ck_layers})

    end = cur.u64("end magic")
    if end != MAGIC_U64:
        raise SlotError("the slot does not end with its magic (it is not whole)")
    if cur.o != size:
        raise SlotError("%d bytes after the end magic" % (size - cur.o))

    return {
        "identity": identity, "identity_fields": fields, "pos": P, "tokens": tokens,
        "hd": HD, "win": win, "ix_hd": ix_hd, "n_layers": L, "n_trunk": nl, "warnings": warnings,
        "layers": layers, "sources": sources, "checkpoints": checkpoints,
    }


# ---------------------------------------------------------------- writer (round-trip tool)
def _u64(v):
    return struct.pack("<Q", int(v))


def _f32le(a):
    return np.ascontiguousarray(np.asarray(a, dtype="<f4")).tobytes()


def _layer_bytes(spec, il, ratios, nl, win, out, checkpoint=False):
    """One layer record. Layer records carry u64 size prefixes (ds4_model.cu:10058-10075); a checkpoint's layer entry
    does not (ds4_model.cu:10104-10111): its ring and compressor bytes follow each other raw."""
    R = ratios[il]
    ring = np.asarray(spec["win"], dtype=np.float32)
    if ring.shape != (win, HD):
        raise SlotError("layer %d: window must be [%d, %d]" % (il, win, HD))
    if not checkpoint:
        out.append(_u64(win * kv_row_bytes("fp8", HD)))
    out.append(quant_fp8_rows(ring).tobytes())
    if R > 1:
        ckv, csc = np.asarray(spec["c_kv"], np.float32), np.asarray(spec["c_score"], np.float32)
        if ckv.shape != (R, HD) or csc.shape != (R, HD):
            raise SlotError("layer %d: compressor group must be [%d, %d]" % (il, R, HD))
        if not checkpoint:
            out.append(_u64(R * HD))
        out.append(_f32le(ckv))
        out.append(_f32le(csc))
    else:
        if spec.get("c_kv") is not None:
            raise SlotError("layer %d has ratio %d: no compressor group" % (il, R))
        if not checkpoint:
            out.append(_u64(0))


def write_slot(path, *, identity, tokens, layers, sources, checkpoints=(), ix_hd=128):
    """Write a DS4SLOT1 file. layers: one dict per layer record (trunk then mtp): {'win': [win,512], 'c_kv', 'c_score'}
    (c_kv / c_score only for ratio > 1). sources: one dict per trunk kv source in ascending layer id:
    {'ckv': [rows,512], 'ik': [rows,ix_hd] or None (zeros written)}. checkpoints: [{'role', 'pos', 'layers': [...]}].
    Values are float and are quantised with the kernels' rules; the file layout is the one in the README."""
    f = parse_identity(identity)
    if f["hd"] != HD:
        raise SlotError("head_dim must be 512")
    win, ratios, mtp = f["win"], f["ratios"], f["mtp"]
    L = len(ratios)
    nl = L - mtp
    tokens = np.asarray(tokens, dtype=np.int32)
    P = int(tokens.shape[0])
    if P <= 0:
        raise SlotError("no tokens")
    if len(layers) != L:
        raise SlotError("%d layer records, identity has %d" % (len(layers), L))
    ident = identity.encode("utf-8")
    out = [_u64(MAGIC_U64), _u64(len(ident)), ident, _u64(P), np.asarray(tokens, dtype="<i4").tobytes()]
    for il in range(L):
        _layer_bytes(layers[il], il, ratios, nl, win, out)
    trunk_kv = sorted(k for k in f["kv_src"] if 0 <= k < nl)
    if len(sources) != len(trunk_kv):
        raise SlotError("%d sources, identity has %d" % (len(sources), len(trunk_kv)))
    for il, spec in zip(trunk_kv, sources):
        R = max(1, ratios[il])
        rows = P // R
        ckv = np.asarray(spec["ckv"], np.float32)
        if ckv.shape != (rows, HD):
            raise SlotError("source of layer %d: rows must be [%d, %d] (P // ratio)" % (il, rows, HD))
        out.append(_u64(rows))
        if rows:
            out.append(quant_fp4_rows(ckv).tobytes() if rows else b"")
            ik = spec.get("ik")
            if ik is None:
                out.append(bytes(rows * kv_row_bytes("fp4p", ix_hd)))
            else:
                ik = np.asarray(ik, np.float32)
                if ik.shape != (rows, ix_hd):
                    raise SlotError("index keys of layer %d must be [%d, %d]" % (il, rows, ix_hd))
                out.append(quant_fp4p_rows(ik).tobytes())
    out.append(_u64(len(checkpoints)))
    for ck in checkpoints:
        out.append(_u64(ck["role"]))
        out.append(_u64(ck["pos"]))
        for il in range(L):
            _layer_bytes(ck["layers"][il], il, ratios, nl, win, out, checkpoint=True)
    out.append(_u64(MAGIC_U64))
    data = b"".join(out)
    with open(path, "wb") as fh:
        fh.write(data)
    return len(data)


# ---------------------------------------------------------------- self-test
def _scalar_fp8_ref(group):
    """Scalar reference of finish quant 1 for one 32-group (ds4_kernels.cu:196-198, 219-221)."""
    a = max(abs(v) for v in group)
    xa = max(a, 1e-4) * (1.0 / 448.0)
    mant, ex = math.frexp(xa)
    e = ex - 1 if mant == 0.5 else ex
    s = 2.0 ** e
    out = []
    for v in group:
        t = min(max(v / s, -448.0), 448.0)
        mag = abs(t)
        if mag == 0:
            r = 0.0
        else:
            m2, e2 = math.frexp(mag)
            step = 2.0 ** -9 if e2 - 1 < -6 else 2.0 ** (e2 - 1 - 3)
            r = min(round(mag / step) * step, 448.0)   # Python round() is ties-to-even
        out.append(math.copysign(r, t) * s)
    return out, e + 127


def _scalar_fp4_ref(group):
    """Scalar reference of finish quant 2 for one 16-group (ds4_kernels.cu:199-201, 222-224), thresholds as e2m1_rt."""
    a = max(abs(v) for v in group)
    mag = max(a, 6.0 * 0.001953125) / 6.0
    m2, e2 = math.frexp(mag)
    s = round(mag / (2.0 ** ((e2 - 1) - 3)) ) * (2.0 ** ((e2 - 1) - 3)) if (e2 - 1) >= -6 else round(mag / 2.0 ** -9) * 2.0 ** -9
    s = min(s, 448.0)
    out = []
    for v in group:
        t = min(max(v / s, -6.0), 6.0)
        x = abs(t)
        if x <= 0.25: r = 0.0
        elif x < 0.75: r = 0.5
        elif x <= 1.25: r = 1.0
        elif x < 1.75: r = 1.5
        elif x <= 2.5: r = 2.0
        elif x < 3.5: r = 3.0
        elif x <= 5.0: r = 4.0
        else: r = 6.0
        out.append(math.copysign(r, t) * s)
    return out, s


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    tmp = tempfile.mkdtemp(prefix="selftest-", dir=here)
    try:
        _selftest_in(tmp)
    finally:
        for name in os.listdir(tmp):
            os.remove(os.path.join(tmp, name))
        os.rmdir(tmp)


def _selftest_in(tmp):
    rng = np.random.default_rng(12345)
    n_ok = 0

    # 1. hand-computed dequantisation
    e4 = e4m3_to_f32(np.array([0x00, 0x38, 0x40, 0x7E, 0x01, 0x08, 0xB8, 0x80, 0x70, 0x78], dtype=np.uint8))
    # 0x70 = e 14, m 0 -> 2^7; 0x78 = e 15, m 0 -> 2^8
    exp4 = np.array([0.0, 1.0, 2.0, 448.0, 2.0 ** -9, 2.0 ** -6, -1.0, -0.0, 128.0, 256.0], dtype=np.float32)
    _check(np.array_equal(e4, exp4) and np.array_equal(np.signbit(e4), np.signbit(exp4)),
           "E4M3 hand codes: %s" % e4)
    _check(np.isnan(e4m3_to_f32(np.array([0x7F], dtype=np.uint8)))[0], "E4M3 0x7F is NaN")
    n_ok += 1

    codes = np.arange(16, dtype=np.uint8)
    e2 = e2m1_to_f32(codes)
    exp2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    _check(np.array_equal(e2, exp2) and np.array_equal(np.signbit(e2), np.signbit(exp2)), "E2M1 hand codes")
    # the source's own construction (ds4_kernels.cu:128-130): FP16 bits ((c&8)<<12 | (c&7)<<9), value 2^-14 each, x 2^14
    fp16 = np.array([(((c & 8) << 12) | ((c & 7) << 9)) for c in range(16)], dtype=np.uint16).view(np.float16)
    _check(np.array_equal(fp16.astype(np.float32) * np.float32(2.0 ** 14), exp2), "E2M1 table == source's FP16 construction")
    n_ok += 1

    ue = ue8m0_to_f32(np.array([127, 129, 120, 0, 126], dtype=np.uint8))
    _check(np.array_equal(ue, np.array([1.0, 4.0, 2.0 ** -7, 0.0, 0.5], dtype=np.float32)), "UE8M0 hand bytes")
    n_ok += 1

    # window row: codes all 1.0 (0x38); group 0 scale 2^2, group 1 onwards 2^0; element 0 = 2.0 (0x40)
    row8 = np.zeros((1, 528), dtype=np.uint8)
    row8[0, :512] = 0x38
    row8[0, 0] = 0x40
    row8[0, 512:528] = 127
    row8[0, 512] = 129
    d8 = decode_fp8_rows(row8)[0]
    exp8 = np.ones(512, dtype=np.float32)
    exp8[:32] = 4.0
    exp8[0] = 8.0
    _check(np.array_equal(d8, exp8), "FP8 window row hand decode")

    # kKvFp4 row: byte0 = 0x21 -> (0.5, 1.0); byte1 = 0xF7 -> (6, -6) at elements 2, 3; byte8 = 0x77 -> 6, 6 at 16, 17
    row4 = np.zeros((1, 288), dtype=np.uint8)
    row4[0, 0] = 0x21
    row4[0, 1] = 0xF7
    row4[0, 8] = 0x77
    row4[0, 256:288] = 0x38          # E4M3 1.0
    row4[0, 257] = 0x40              # group 1 (elements 16..31): 2.0
    d4 = decode_fp4_rows(row4)[0]
    _check(d4[0] == 0.5 and d4[1] == 1.0 and d4[2] == 6.0 and d4[3] == -6.0, "FP4 nibble order: %s" % d4[:4])
    _check(d4[16] == 12.0 and d4[17] == 12.0 and d4[18] == 0.0, "FP4 per-16 scale: %s" % d4[16:19])
    n_ok += 1

    # kKvFp4p row (d = 128): byte0 = 0x9 -> (-0.5, 0); bytes 64..67 scales: 127 (group 0), 126 (group 1: x0.5); byte16 = 0x07
    rowp = np.zeros((1, 80), dtype=np.uint8)
    rowp[0, 0] = 0x09
    rowp[0, 64] = 127
    rowp[0, 65] = 126
    rowp[0, 16] = 0x07
    dp = decode_fp4p_rows(rowp, 128)[0]
    _check(dp[0] == -0.5 and dp[1] == 0.0 and dp[32] == 3.0, "FP4p hand decode: %s %s %s" % (dp[0], dp[1], dp[32]))
    n_ok += 1

    _check(kv_row_bytes("fp8", 512) == 528 and kv_row_bytes("fp4", 512) == 288 and kv_row_bytes("fp4p", 128) == 80,
           "row sizes 528/288/80")
    n_ok += 1

    # 2. encoders against the scalar reference of the kernel rules (random rows)
    for _ in range(6):
        x = (rng.standard_normal(512) * 3.0).astype(np.float32)
        x[::37] *= 40.0
        x[5] = 0.0
        ref8 = []
        ref8_scales = []
        for g in range(16):
            vals, sc = _scalar_fp8_ref(list(map(float, x[g * 32:(g + 1) * 32])))
            ref8 += vals
            ref8_scales.append(sc)
        got8 = decode_fp8_rows(quant_fp8_rows(x[None, :]))[0]
        _check(np.array_equal(got8, np.array(ref8, dtype=np.float32)), "FP8 encoder == scalar reference")
        packed8 = quant_fp8_rows(x[None, :])[0]
        _check(list(packed8[512:528]) == ref8_scales, "FP8 UE8M0 bytes == scalar reference")
        ref4 = []
        for g in range(32):
            vals, _s = _scalar_fp4_ref(list(map(float, x[g * 16:(g + 1) * 16])))
            ref4 += vals
        got4 = decode_fp4_rows(quant_fp4_rows(x[None, :]))[0]
        _check(np.array_equal(got4, np.array(ref4, dtype=np.float32)), "FP4 encoder == scalar reference")
    n_ok += 1

    # 3. on-grid values re-encode exactly (encoders are exact on their own output)
    z = (rng.standard_normal((3, 512)) * 2.0).astype(np.float32)
    once = decode_fp8_rows(quant_fp8_rows(z))
    _check(np.array_equal(decode_fp8_rows(quant_fp8_rows(once)), once), "FP8 idempotent on its grid")
    once4 = decode_fp4_rows(quant_fp4_rows(z))
    _check(np.array_equal(decode_fp4_rows(quant_fp4_rows(once4)), once4), "FP4 idempotent on its grid")
    n_ok += 1

    # 4. round trips through write_slot / read_slot for several positions
    win = 8
    ratios = [4, 0, 4, 0]           # trunk 0 (kv src, ratio 4), 1 (window only), 2 (kv src + index keys), mtp 3
    ident = ("strata-ds4-session-3 engine=selftest mtp=1 dim=8 hd=512 win=%d ratios=%s, kv=0,2, ix=2, "
             "ds4.txt:11 engram.bin:22 tensors.txt:33 model.bin:44") % (win, ",".join(map(str, ratios)))

    def rand_layers(R_list):
        out = []
        for il, R in enumerate(R_list):
            spec = {"win": (rng.standard_normal((win, HD)) * 2.0).astype(np.float32)}
            if R > 1:
                spec["c_kv"] = (rng.standard_normal((R, HD))).astype(np.float32)
                spec["c_score"] = (rng.standard_normal((R, HD))).astype(np.float32)
            out.append(spec)
        return out

    for P in (10, 8, 3, 1):
        lay_in = rand_layers(ratios)
        srcs_in = []
        for il, use_ik in ((0, False), (2, True)):
            R = ratios[il]
            rows = P // R
            ckv = (rng.standard_normal((rows, HD)) * 2.0).astype(np.float32)
            ik = (rng.standard_normal((rows, 128)) * 2.0).astype(np.float32) if use_ik else None
            srcs_in.append({"ckv": ckv, "ik": ik})
        toks = np.arange(100, 100 + P, dtype=np.int32)
        path = os.path.join(tmp, "slot-P%d.bin" % P)
        nbytes = write_slot(path, identity=ident, tokens=toks, layers=lay_in, sources=srcs_in)
        rd = read_slot(path, ix_hd=128)
        _check(rd["identity"] == ident and rd["pos"] == P and np.array_equal(rd["tokens"], toks), "header")
        _check(os.path.getsize(path) == nbytes, "size")
        _check(rd["n_layers"] == 4 and rd["n_trunk"] == 3, "layer counts")
        _check(rd["warnings"] == [], "no warnings: %s" % rd["warnings"])
        _check(rd["layers"][3]["is_mtp"] and rd["layers"][3]["name"] == "mtp.0.", "mtp record name")
        _check(rd["layers"][0]["name"] == "layers.0.", "trunk record name")

        for il, lay in enumerate(rd["layers"]):
            want_win = decode_fp8_rows(quant_fp8_rows(lay_in[il]["win"]))
            _check(np.array_equal(lay["win_rows"], want_win), "layer %d window rows (P=%d)" % (il, P))
            err = np.abs(lay["win_rows"] - lay_in[il]["win"])
            bound = 0.0625 * np.abs(lay_in[il]["win"]) + 2e-3 * np.abs(lay_in[il]["win"]).max()
            _check(np.all(err <= bound), "layer %d window error bound" % il)
            _check(np.array_equal(lay["win_pos"], ring_positions(P, win)), "window positions")
            if ratios[il] > 1:
                _check(np.array_equal(lay["c_kv"], lay_in[il]["c_kv"]), "layer %d c_kv exact (float32)" % il)
                _check(np.array_equal(lay["c_score"], lay_in[il]["c_score"]), "layer %d c_score exact" % il)
                _check(np.array_equal(lay["c_pos"], group_positions(P, ratios[il])), "group positions")
            else:
                _check(lay["c_kv"] is None and lay["c_pos"] is None, "no compressor on layer %d" % il)

        for j, src in enumerate(rd["sources"]):
            il = src["layer"]
            R = ratios[il]
            rows = P // R
            _check(src["rows"] == rows and src["ratio"] == R, "source %d rows/ratio" % j)
            _check(np.array_equal(src["ckv"], decode_fp4_rows(quant_fp4_rows(srcs_in[j]["ckv"]))) if rows else src["ckv"].shape == (0, HD),
                   "source %d ckv" % j)
            _check(np.array_equal(src["row_first_token"], np.arange(rows) * R), "row first token")
            _check(np.array_equal(src["row_last_token"], np.arange(rows) * R + R - 1), "row last token")
            _check(np.array_equal(src["rope_pos"], np.arange(rows) * R), "rope positions")
            if srcs_in[j]["ik"] is None:
                _check(src["ik"] is None and not src["ik_present"], "source %d has no index keys" % j)
            else:
                _check(src["ik_present"], "source %d index keys present" % j)
                if rows:
                    _check(np.array_equal(src["ik"], decode_fp4p_rows(quant_fp4p_rows(srcs_in[j]["ik"]), 128)),
                           "source %d index keys" % j)
                else:
                    _check(src["ik"].shape == (0, 128), "empty index keys")

        # second round: read -> write -> read gives the same values (re-encoding is exact on the grid)
        lay2 = []
        for lay in rd["layers"]:
            spec = {"win": lay["win_rows"]}
            if lay["c_kv"] is not None:
                spec["c_kv"], spec["c_score"] = lay["c_kv"], lay["c_score"]
            lay2.append(spec)
        srcs2 = [{"ckv": s["ckv"], "ik": s["ik"]} for s in rd["sources"]]
        path2 = os.path.join(tmp, "slot-P%d-again.bin" % P)
        write_slot(path2, identity=ident, tokens=rd["tokens"], layers=lay2, sources=srcs2)
        rd2 = read_slot(path2, ix_hd=128)
        for a, b in zip(rd["layers"], rd2["layers"]):
            _check(np.array_equal(a["win_rows"], b["win_rows"]), "re-read window values")
        for a, b in zip(rd["sources"], rd2["sources"]):
            _check(np.array_equal(a["ckv"], b["ckv"]), "re-read ckv values")
        n_ok += 1

        # checkpoints: round trip of one checkpoint
        if P == 8:
            cks = [{"role": 1, "pos": 4, "layers": rand_layers(ratios)}]
            path3 = os.path.join(tmp, "slot-P8-ck.bin")
            write_slot(path3, identity=ident, tokens=toks, layers=lay_in, sources=srcs_in, checkpoints=cks)
            rd3 = read_slot(path3, ix_hd=128)
            _check(len(rd3["checkpoints"]) == 1 and rd3["checkpoints"][0]["role"] == 1 and rd3["checkpoints"][0]["pos"] == 4,
                   "checkpoint header")
            _check(np.array_equal(rd3["checkpoints"][0]["layers"][0]["c_kv"], cks[0]["layers"][0]["c_kv"]),
                   "checkpoint c_kv exact")
            _check(np.array_equal(rd3["checkpoints"][0]["layers"][2]["win_rows"],
                                  decode_fp8_rows(quant_fp8_rows(cks[0]["layers"][2]["win"]))),
                   "checkpoint window rows")
            n_ok += 1

    # 5. the hand-computed position example (P = 10, win = 8, ratio 4): exact labels
    p10 = read_slot(os.path.join(tmp, "slot-P10.bin"), ix_hd=128)
    _check(np.array_equal(p10["layers"][0]["win_pos"], [8, 9, 2, 3, 4, 5, 6, 7]), "ring positions for P=10")
    _check(np.array_equal(p10["layers"][0]["c_pos"], [8, 9, 6, 7]), "partial group slots for P=10")
    _check(np.array_equal(p10["sources"][1]["row_first_token"], [0, 4]), "source rows for P=10")
    p3 = read_slot(os.path.join(tmp, "slot-P3.bin"), ix_hd=128)
    _check(np.array_equal(p3["layers"][0]["c_pos"], [0, 1, 2, -1]), "partial group for P=3 (slot 3 empty)")
    _check(list(p3["layers"][0]["win_pos"]) == [0, 1, 2, -1, -1, -1, -1, -1], "ring positions for P=3 (only 0..2 exist)")
    n_ok += 1

    # 6. damaged files are refused
    good = os.path.join(tmp, "slot-P10.bin")
    raw = open(good, "rb").read()
    bad_magic = os.path.join(tmp, "bad-magic.bin")
    open(bad_magic, "wb").write(b"DS4SLOT2" + raw[8:])
    trunc = os.path.join(tmp, "trunc.bin")
    open(trunc, "wb").write(raw[:-100])
    trail = os.path.join(tmp, "trail.bin")
    open(trail, "wb").write(raw + b"\x00" * 8)
    for bad in (bad_magic, trunc, trail):
        try:
            read_slot(bad)
        except SlotError:
            continue
        raise AssertionError("a damaged file was accepted: " + os.path.basename(bad))
    n_ok += 1

    print("ds4slot self-test: %d groups passed" % n_ok)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest()
    elif len(sys.argv) > 1:
        import json
        d = read_slot(sys.argv[1])
        print(json.dumps({"identity": d["identity"], "pos": d["pos"], "layers": len(d["layers"]),
                          "sources": [(s["layer"], s["rows"]) for s in d["sources"]],
                          "warnings": d["warnings"]}, indent=1))
    else:
        _selftest()
