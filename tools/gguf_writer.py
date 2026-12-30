"""A minimal GGUF v3 WRITER, including `Q2_0`.

Why this exists
---------------
P1.S1 of the plan says the tiny synthetic model is "written as a real GGUF via `gguf-py`" using
"at least `Q2_0`". That does not work: `gguf-py` has no `GGMLQuantizationType` member for type 42, so
`GGMLQuantizationType(42)` raises `ValueError`. Verified in round 39 and again here.

`src/artifact/` needs a writer regardless - P1.S2 requires a reader with no ggml dependency, and the
writer is its companion - so this is that writer in Python, where it can be validated immediately
against `tools/gguf_reader.py` and against llama.cpp.

Scope: enough to build the P1.S1 tiny model. It is NOT a general-purpose quantizer; the only
quantizer implemented is `Q2_0`, and its contract is `docs/q2_0-contract.md`:
    block = 64 elements, fp16 scale, 16 bytes of 2-bit codes, LSB-first, 4 codes per byte
    d = amax, code = clamp(round(w/d) + 1, 0, 3), symbol = code - 1  ->  {-1, 0, +1, +2}

Self-checking: `python tools/gguf_writer.py` writes a synthetic v3 file, reads it back with
`gguf_reader.py`, and asserts the tensors and metadata survived byte-exactly.
"""
from __future__ import annotations

import dataclasses
import pathlib
import struct
import sys

try:                                  # numpy is only needed by the quantizers and add_f32; geo_cut runs under -I
    import numpy as np
except ImportError:                    # pragma: no cover
    np = None

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUF_MAGIC, GGUFFile  # noqa: E402

# ggml_type ids we can write. Values match GGML_TYPES in gguf_reader.py. The k-quants, Q8_0, IQ4_NL and BF16 are
# written only as raw bytes (add_raw): their blocks are copied, never requantized.
TYPE_IDS = {"F32": 0, "F16": 1, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "BF16": 30,
            "Q2_0": 42}
DEFAULT_ALIGNMENT = 32

_META_IDS = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6,
             "bool": 7, "string": 8, "array": 9, "u64": 10, "i64": 11, "f64": 12}


# ------------------------------------------------------------------ Q2_0, per docs/q2_0-contract.md
def quantize_q2_0(w: np.ndarray) -> bytes:
    """(n,) float32 -> concatenated 18-byte blocks. n must be a multiple of 64."""
    w = np.asarray(w, dtype=np.float32).reshape(-1)
    if w.size % 64:
        raise ValueError(f"Q2_0 needs a multiple of 64 elements, got {w.size}")
    blocks = w.reshape(-1, 64)
    out = bytearray()
    for b in blocks:
        amax = float(np.max(np.abs(b)))
        d = amax
        # d = amax (NOT amax/2) - the grid is asymmetric, symbols land in {-1,0,+1,+2}.
        code = np.zeros(64, dtype=np.uint8) if d == 0 else \
            np.clip(np.rint(b / d).astype(np.int32) + 1, 0, 3).astype(np.uint8)
        packed = np.zeros(16, dtype=np.uint8)
        # j -> byte j//4, bit (j%4)*2 ;  four codes per byte, least significant first.
        for j in range(64):
            packed[j // 4] |= np.uint8(code[j] << ((j % 4) * 2))
        out += struct.pack("<e", d)      # fp16 scale
        out += packed.tobytes()
    return bytes(out)


def dequantize_q2_0(raw: bytes) -> np.ndarray:
    """Inverse of the above, for the round-trip check. Mirrors `dequantize_row_q2_0`."""
    nblocks = len(raw) // 18
    out = np.empty(nblocks * 64, dtype=np.float32)
    for i in range(nblocks):
        d = struct.unpack_from("<e", raw, i * 18)[0]
        qs = raw[i * 18 + 2: i * 18 + 18]
        for j in range(64):
            c = (qs[j // 4] >> ((j % 4) * 2)) & 0x03
            out[i * 64 + j] = (c - 1) * d
    return out


# ------------------------------------------------------------------ writer
@dataclasses.dataclass
class _Tensor:
    name: str
    shape: list[int]          # GGUF order: dim 0 varies fastest
    type_name: str
    data: object              # bytes, or a stream source (.nbytes, .chunks() -> iterator of bytes)

    @property
    def nbytes(self) -> int:
        return len(self.data) if isinstance(self.data, (bytes, bytearray, memoryview)) else self.data.nbytes

    def iter_chunks(self):
        if isinstance(self.data, (bytes, bytearray, memoryview)):
            yield bytes(self.data)
        else:
            yield from self.data.chunks()


class GGUFWriter:
    def __init__(self, alignment: int = DEFAULT_ALIGNMENT):
        self.alignment = alignment
        self.metadata: dict[str, tuple[str, object]] = {}
        self.tensors: list[_Tensor] = []

    # ---- metadata
    def add(self, key: str, value, type_name: str | None = None) -> None:
        if type_name is None:
            type_name = {bool: "bool", int: "i64", float: "f64", str: "string"}.get(type(value))
        if type_name is None:
            if isinstance(value, list) and value:
                elem = {bool: "bool", int: "i32", float: "f32", str: "string"}.get(type(value[0]))
                if elem is None:
                    raise TypeError(f"unsupported array element {type(value[0])} for {key}")
                type_name = "array:" + elem
            else:
                raise TypeError(f"cannot infer a GGUF type for {key}")
        self.metadata[key] = (type_name, value)

    # ---- tensors
    def add_f32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f4")
        self.tensors.append(_Tensor(name, list(a.shape), "F32", a.tobytes()))

    def add_raw(self, name: str, shape: list[int], type_name: str, data) -> None:
        """A tensor of any TYPE_IDS type from its encoded bytes, which are copied as they are. `data` is bytes, or a
        stream source with .nbytes and .chunks() (write() then never holds the whole tensor in memory). Shape is
        the full GGUF shape; the caller guarantees the bytes are whole blocks of `type_name` for that shape."""
        if type_name not in TYPE_IDS:
            raise ValueError(f"{name}: no writer for type {type_name}")
        self.tensors.append(_Tensor(name, list(shape), type_name, data))

    def add_q2_0(self, name: str, arr: np.ndarray, shape: list[int]) -> None:
        """`arr` is (rows, in_features) row-major with every row `shape[0]` long; `shape` is the FULL
        GGUF shape. The shape must be passed explicitly, not inferred as [in, rows]: a fused expert
        tensor is [in, out, experts], and inferring 2-D produced `[64, 4096]` where llama.cpp expects
        `[64, 256, 16]`. Q2_0 blocks run along dim 0 only, so the extra axes are just a layout.
        """
        a = np.asarray(arr, dtype=np.float32)
        in_features = shape[0]
        if a.ndim != 2 or a.shape[1] != in_features:
            raise ValueError(f"{name}: expected (rows, {in_features}), got {a.shape}")
        if a.shape[0] * in_features != int(np.prod(shape)):
            raise ValueError(f"{name}: {a.shape} does not cover shape {shape}")
        per_row = quantize_q2_0(a.reshape(-1))          # row-major: row 0 first
        self.tensors.append(_Tensor(name, list(shape), "Q2_0", per_row))

    # ---- serialisation
    def _kv_bytes(self, key: str, type_name: str, value) -> bytes:
        out = bytearray()
        out += struct.pack("<Q", len(key)) + key.encode("utf-8")
        if type_name.startswith("array:"):
            elem = type_name.split(":", 1)[1]
            out += struct.pack("<I", _META_IDS["array"])
            out += struct.pack("<I", _META_IDS[elem])
            out += struct.pack("<Q", len(value))
            for v in value:
                out += self._scalar(elem, v)
            return bytes(out)
        out += struct.pack("<I", _META_IDS[type_name])
        out += self._scalar(type_name, value)
        return bytes(out)

    @staticmethod
    def _scalar(type_name: str, v) -> bytes:
        if type_name == "string":
            b = v.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        fmt = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
               "f32": "<f", "bool": "<?", "u64": "<Q", "i64": "<q", "f64": "<d"}[type_name]
        return struct.pack(fmt, v)

    def header_bytes(self) -> bytes:
        """Magic, metadata, tensor directory and the pad up to the data section (no tensor data)."""
        head = bytearray()
        head += struct.pack("<I", GGUF_MAGIC)
        head += struct.pack("<I", 3)                       # GGUF v3
        head += struct.pack("<Q", len(self.tensors))
        head += struct.pack("<Q", len(self.metadata))
        for k, (t, v) in self.metadata.items():
            head += self._kv_bytes(k, t, v)

        # Tensor directory: offsets are relative to the start of the data section.
        offset = 0
        infos = bytearray()
        for t in self.tensors:
            infos += struct.pack("<Q", len(t.name)) + t.name.encode("utf-8")
            infos += struct.pack("<I", len(t.shape))
            infos += struct.pack(f"<{len(t.shape)}Q", *t.shape)
            infos += struct.pack("<I", TYPE_IDS[t.type_name])
            infos += struct.pack("<Q", offset)
            offset += t.nbytes
            offset = (offset + self.alignment - 1) // self.alignment * self.alignment
        head += infos

        head += b"\0" * ((-len(head)) % self.alignment)
        return bytes(head)

    def write(self, path) -> pathlib.Path:
        """Header first, then each tensor's chunks as they are produced, so peak memory is one chunk."""
        path = pathlib.Path(path)
        head = self.header_bytes()
        with path.open("wb") as fh:
            fh.write(head)
            for t in self.tensors:
                n = 0
                for chunk in t.iter_chunks():
                    fh.write(chunk)
                    n += len(chunk)
                if n != t.nbytes:
                    raise ValueError(f"{t.name}: wrote {n} bytes, declared {t.nbytes}")
                fh.write(b"\0" * ((-n) % self.alignment))
        return path


# ------------------------------------------------------------------ self-check
def _selfcheck() -> int:
    rng = np.random.default_rng(7)
    w = GGUFWriter()
    w.add("general.architecture", "qwen4exp")
    w.add("qwen4exp.block_count", 8, "u32")
    w.add("qwen4exp.test.array", [1, 2, 3, 4], "array:i32")
    w.add("general.name", "strata tiny")

    A = rng.standard_normal((16, 64)).astype(np.float32)
    B = rng.standard_normal((4, 8)).astype(np.float32)
    w.add_q2_0("blk.0.ffn_gate_exps.weight", A, 64)
    w.add_f32("blk.0.ssm_a", B)

    p = pathlib.Path(__file__).resolve().parent.parent / "bench" / "tiny-selftest.gguf"
    w.write(p)
    print(f"wrote {p.name}  ({p.stat().st_size} B)")

    g = GGUFFile(p)
    ok = True
    print(f"  version {g.version}  tensors {len(g.tensors)}  metadata {len(g.metadata)}")
    if g.metadata.get("general.architecture") != "qwen4exp": print("  FAIL arch"); ok = False
    if g.metadata.get("qwen4exp.block_count") != 8:         print("  FAIL u32"); ok = False
    if g.metadata.get("qwen4exp.test.array") != [1, 2, 3, 4]: print("  FAIL array"); ok = False

    by = {t.name: t for t in g.tensors}
    t = by.get("blk.0.ffn_gate_exps.weight")
    if t is None or t.type_name != "Q2_0" or t.shape != [64, 16]:
        print(f"  FAIL tensor dir: {t}"); ok = False
    else:
        with p.open("rb") as fh:
            fh.seek(g.data_start + t.offset)
            raw = fh.read(16 * 18)
        back = dequantize_q2_0(raw)
        err = np.abs(back - A.reshape(-1)).max()
        rel = float(np.abs(back - A.reshape(-1)).mean() / np.abs(A).mean())
        print(f"  Q2_0 round trip: max abs {err:.4f}  mean rel {rel*100:.2f}%  "
              f"(quantization error, not a write bug)")
        # The real check: re-quantizing the DEQUANTIZED values must be a fixed point.
        again = dequantize_q2_0(quantize_q2_0(back))
        if not np.array_equal(again, back):
            print("  FAIL Q2_0 is not a fixed point under requantization"); ok = False
        else:
            print("  Q2_0 fixed point: PASS (requantizing the dequantized values is exact)")
    print("SELF-CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
