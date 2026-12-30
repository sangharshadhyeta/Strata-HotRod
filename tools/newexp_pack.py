"""tools/newexp_pack.py - living model (DESIGN-living-model.md section 0): trained new experts -> side files in the
host's expert blob layout.  Never writes the base pack or the GGUF.

    python tools/newexp_pack.py --gguf <host shard 1> --input <newexp dir> --out <side dir> [--ggml-lib libggml.so]

Input (written by the training side): <newexp dir>/meta.json with {"format": "newexp-v1", "layers": [L, ...],
"n_new": N, ...} and <newexp dir>/layer_<L>.npz, one array per expert tensor suffix of the host layer
(ffn_gate_exps.weight, ffn_up_exps.weight, ffn_down_exps.weight), float32, numpy shape [N, rows, cols] in the
GGUF's order (GGUF ne = [cols, rows, N]: cols is the contiguous one).

Output: <side dir>/layer_<L>.newexp, one per layer:

    bytes 0..4095   header (little endian, fields below), zero padded
    bytes 4096..    N blobs of blob_bytes, blob i = expert i's [gate rows | up rows | down rows] exactly as the host
                    pack stores an expert (iq_pack.expert_layout: the same types, the same row bytes, the same
                    blob size for that layer).

Header fields (struct "<8sIIIIIIIIQQQQQ32s"):
    magic "STRNEWX1", version 1, layer, n_new, n_expert (the host's, 256), model_embd, expert_ff, gu_type, d_type,
    blob_bytes, gate_bytes, up_bytes, down_bytes, data_offset (4096), fingerprint (sha256 of the host's canonical
    experts source: shard names and sizes and native_experts.txt, as iq_pack.experts_source gives it).
    gu_type / d_type are the ggml types of the rows (the host's for --format native; F16 = 1; Q8_0 = 8).

The quantiser is ggml's own (ggml_quantize_chunk, loaded from libggml); the layout and the geometry are iq_pack's.
An i-quant that ggml refuses without an importance matrix (IQ2_XXS, IQ2_XS, IQ1_S) is refused unless
--uniform-imatrix is given (all-ones weights, which the host's own importance matrix is not).

Formats (--format), measured by tools/test_newexp_pack.py on host layer 39 (IQ3_S gate/up/down, 4 experts):
    native  the host's types; lossy: relative weight error 5.6% (on host values) and y error 14-15%; 1,351,680 B/expert.
            ggml's IQ3_S encoder without an importance matrix gives 16.6% on Gaussian weights of the same shape, and
            does not re-quantise its own output exactly (3.3%), so the bytes never equal the host's.
    q8_0    ggml Q8_0 rows: weight error 0.7%, y error 1.4%; 3,342,336 B/expert.
    f16     F16 rows: weight error 2e-4 (rounding only), y error 3e-4; 6,291,456 B/expert.

Engine code needed to load a side file (none written here; see the module's docs in DESIGN-living-model.md):
  1. a loader for layer_<L>.newexp: the 4096-byte header (magic, version, layer, n_new, n_expert, geometry, types,
     blob size, the fingerprint checked against the host's own shard sizes and native_experts.txt);
  2. the blob addressing of an experts.bin: blob e of the file is at data_offset + e * blob_bytes, the same
     arithmetic as ExpertLayout::blob_offset with a base offset;
  3. a NativeFmt per new layer from native_fmt(gu_type, d_type, n_embd, n_ff): no change, since ggml-cpu has vec_dot
     for native host types, F16 and Q8_0 (the CPU kernels are then the same code);
  4. the expert id space: the router names experts 0..n_expert-1, and the caches and tiers index layer * n_expert +
     expert.  New experts need ids n_expert.. or a second table, which is the real engine work (not done here);
  5. GPU residency of F16 or Q8_0 blobs would need the GPU expert kernels for those types (not checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import iq_pack as P  # noqa: E402

MAGIC = b"STRNEWX1"
VERSION = 1
HEADER = 4096
HEADER_FMT = "<8sIIIIIIIIQQQQQ32s"
FORMAT = "newexp-v1"
SUFFIX = {"gate": "ffn_gate_exps.weight", "up": "ffn_up_exps.weight", "down": "ffn_down_exps.weight"}


def host_layout(gguf: pathlib.Path):
    """The host model: (model, layout rows by layer, n_expert, fingerprint hex, pack_layers, metadata).  The layout is
    iq_pack.expert_layout's, the same table the host pack's native_experts.txt is written from."""
    model = P.Model(gguf)
    md = model.files[0].metadata
    arch = md.get("general.architecture", "")
    nextn = int(md.get(arch + ".nextn_predict_layers", 0))
    pack_layers = int(md[arch + ".block_count"]) - nextn
    got = P.expert_layout(model, gguf, pack_layers)
    if isinstance(got, str):
        raise SystemExit(got)
    layout, text, n_expert, total = got
    fp = hashlib.sha256(json.dumps(P.experts_source(model, text, total), sort_keys=True).encode()).hexdigest()
    return model, {row[0]: row for row in layout}, n_expert, fp


def ids_of(type_name: str) -> int:
    return {name: i for i, name in G.GGML_TYPES.items()}[type_name]


def read_meta(indir: pathlib.Path) -> dict:
    meta_path = indir / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} is missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise SystemExit(f"meta.json format is {meta.get('format')!r}, expected {FORMAT!r}")
    if not isinstance(meta.get("n_new"), int) or meta["n_new"] < 1:
        raise SystemExit("meta.json n_new must be a positive integer")
    if not meta.get("layers"):
        raise SystemExit("meta.json names no layers")
    return meta


def convert_layer(lib, layer: int, ts, n_expert: int, arrays, n_new: int, uniform: bool, fmt: str):
    """(blob, per-role bytes): the (n_new, blob) uint8 array of gate | up | down per expert, in the format `fmt`:
    "native" = the host's own types for this layer (ggml quantiser, lossy), "f16" = F16 (iq_pack.f16_values, rounds
    to nearest-even, no quantiser)."""
    per_expert, per = [], []
    for role, t in zip(P.ROLES, ts):
        if role not in arrays:
            raise SystemExit(f"layer {layer}: array {SUFFIX[role]} is missing")
        arr = arrays[role]
        rows, cols = int(t.shape[1]), int(t.shape[0])            # GGUF ne = [cols, rows, expert]
        if arr.shape != (n_new, rows, cols):
            raise SystemExit(f"layer {layer} {SUFFIX[role]}: shape {arr.shape}, expected {(n_new, rows, cols)}")
        if not np.isfinite(arr).all():
            raise SystemExit(f"layer {layer} {SUFFIX[role]}: non-finite values")
        flat = arr.reshape(n_new * rows, cols)
        if fmt == "f16":
            data = P.f16_values(flat, SUFFIX[role]).astype("<f2").tobytes()
        elif fmt == "q8_0":
            data = P.quantize_rows(lib, "Q8_0", flat)           # no importance matrix; ggml's Q8_0 quantiser
        else:
            im = np.ones(cols, dtype=np.float32) if (uniform and t.type_name in P.IMATRIX_REQUIRED) else None
            try:
                data = P.quantize_rows(lib, t.type_name, flat, im)
            except ValueError as e:
                raise SystemExit(f"layer {layer} {SUFFIX[role]}: {e}")
        size = len(data) // n_new
        if fmt == "native" and size != t.expected_bytes() // n_expert:
            raise SystemExit(f"layer {layer} {SUFFIX[role]}: {size} bytes per expert, host has "
                             f"{t.expected_bytes() // n_expert}")
        per.append(size)
        per_expert.append(np.frombuffer(data, dtype=np.uint8).reshape(n_new, size))
    return np.concatenate(per_expert, axis=1), per


def write_side(path: pathlib.Path, layer, n_new, n_expert, model_embd, expert_ff, type_ids, per, blob, fp: str):
    """Header (4096 bytes) and the blobs.  type_ids = (gate/up, down) ggml type ids of the blob's rows."""
    head = struct.pack(HEADER_FMT, MAGIC, VERSION, layer, n_new, n_expert, model_embd, expert_ff,
                       type_ids[0], type_ids[1], blob.shape[1], per[0], per[1], per[2], HEADER,
                       bytes.fromhex(fp))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fo:
        fo.write(head + b"\0" * (HEADER - len(head)))
        fo.write(np.ascontiguousarray(blob).tobytes())
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the host model's shard 1 (read only)")
    ap.add_argument("--input", required=True, type=pathlib.Path, help="the newexp-v1 directory")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="the side-file folder (created; never a pack)")
    ap.add_argument("--ggml-lib", help="libggml shared library (default: $STRATA_GGML_LIB)")
    ap.add_argument("--format", choices=("native", "f16", "q8_0"), default="native",
                    help="native: the host's types for the layer (ggml quantiser, lossy, the host blob size); "
                         "f16: F16 rows (rounding only; about 4.7x the native size); q8_0: ggml Q8_0 rows (about "
                         "2.5x the native size)")
    ap.add_argument("--uniform-imatrix", action="store_true",
                    help="quantise IQ2_XXS / IQ2_XS / IQ1_S with all-ones importance weights (ggml needs one; the "
                         "host's own importance matrix is not available, so the bytes will not match the host's)")
    a = ap.parse_args()

    meta = read_meta(a.input)
    gguf = pathlib.Path(a.gguf).absolute()
    model, layout, n_expert, fp = host_layout(gguf)
    layers = [int(x) for x in meta["layers"]]
    n_new = int(meta["n_new"])
    for l in layers:
        if l not in layout:
            raise SystemExit(f"layer {l} is not an expert layer of this model (0..{max(layout)})")
    out = a.out.absolute()
    if (out / "native_experts.txt").exists() or (out / "experts.bin").exists() or out == gguf.parent:
        raise SystemExit(f"{out} is a model pack (or the model's folder); the side files go to a folder of their own")
    lib = P.load_ggml(a.ggml_lib) if a.format in ("native", "q8_0") else None
    out.mkdir(parents=True, exist_ok=True)

    # every layer is converted in memory and checked before the first file is written
    done = []
    for l in layers:
        npz_path = a.input / f"layer_{l}.npz"
        if not npz_path.is_file():
            raise SystemExit(f"{npz_path} is missing")
        row = layout[l]
        ts = row[5]
        with np.load(npz_path) as z:
            names = set(z.files)
            arrays = {}
            for role in P.ROLES:
                key = SUFFIX[role]
                if key not in names:
                    raise SystemExit(f"{npz_path.name}: array {key} is missing (has {sorted(names)})")
                arrays[role] = np.asarray(z[key], dtype=np.float32)
        blob, per = convert_layer(lib, l, ts, n_expert, arrays, n_new, a.uniform_imatrix, a.format)
        if a.format in ("f16", "q8_0"):
            name = "F16" if a.format == "f16" else "Q8_0"
            type_ids = (ids_of(name), ids_of(name))
        else:
            type_ids = (ts[0].type_id, ts[2].type_id)
        model_embd, expert_ff = int(ts[0].shape[0]), int(ts[0].shape[1])
        done.append((l, type_ids, per, blob, model_embd, expert_ff, ts))

    for l, type_ids, per, blob, model_embd, expert_ff, ts in done:
        path = out / f"layer_{l}.newexp"
        write_side(path, l, n_new, n_expert, model_embd, expert_ff, type_ids, per, blob, fp)
        print(f"layer {l:2d}: {n_new} experts, blob {blob.shape[1]} bytes ({a.format}, host {ts[0].type_name}/"
              f"{ts[2].type_name}) -> {path} ({HEADER + blob.size} bytes)")
    print(f"fingerprint {fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
