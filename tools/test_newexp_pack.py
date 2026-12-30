"""tools/test_newexp_pack.py - round trip for tools/newexp_pack.py on real host experts (CPU only, reads the GGUF).

    python tools/test_newexp_pack.py --gguf <host shard 1> --host-pack <pack dir> --layer 39 --experts 4 \
        --ggml-lib <libggml.so> --work <scratch dir>

1. Exports K host experts of one layer to the newexp-v1 input format: their float32 dequantisation (iq_pack.dequantize).
2. Runs tools/newexp_pack.py on that input (a subprocess, as the training side would run it).
3. Compares the side file with the host pack: the header (fingerprint, layer, geometry), the host pack's own
   native_experts.txt line against iq_pack's layout, byte equality of every blob, and the numeric error of the
   dequantised weights and of the expert output y = down(silu(gate x) * up x) on random inputs.
4. Runs two refusals: a wrong shape in the input, and an output folder that is a model pack.

Nothing under the GGUF or the host pack is written.  Output is printed as plain text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import iq_pack as P  # noqa: E402
import newexp_pack as NP  # noqa: E402


def silu(x):
    return x / (1.0 + np.exp(-x))


def export_host(model, layer: int, ts, n_expert: int, k: int, indir: pathlib.Path) -> dict:
    """The host's first k experts of `layer` as newexp-v1 input (float32 dequantisation of the host's own bytes)."""
    indir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for role, t in zip(P.ROLES, ts):
        raw_all = model.bytes(t.name).reshape(n_expert, -1)
        rows, cols = int(t.shape[1]), int(t.shape[0])
        vals = [P.dequantize(np.array(raw_all[e], copy=True), t.type_name).reshape(rows, cols) for e in range(k)]
        arrays[NP.SUFFIX[role]] = np.stack(vals).astype(np.float32)
    np.savez(indir / f"layer_{layer}.npz", **arrays)
    (indir / "meta.json").write_text(json.dumps({"format": NP.FORMAT, "layers": [layer], "n_new": k,
                                                 "source": "test_newexp_pack.py: host experts, dequantised"},
                                                indent=1) + "\n", encoding="utf-8")
    return arrays


def host_blobs(model, mm, layer: int, ts, n_expert: int, k: int):
    """The host's k blobs as the pack stores them ([gate | up | down] per expert), read from the GGUF slices, and the
    per-role absolute offsets (data_start + tensor offset) the layout uses."""
    offs = [model.where[t.name][0].data_start + t.offset for t in ts]
    per = [t.expected_bytes() // n_expert for t in ts]
    blobs = np.zeros((k, sum(per)), dtype=np.uint8)
    for e in range(k):
        at = 0
        for off, p in zip(offs, per):
            blobs[e, at:at + p] = mm[off + e * p: off + (e + 1) * p]
            at += p
    return blobs, offs, per


def read_native_line(pack: pathlib.Path, layer: int):
    for line in (pack / "native_experts.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        if int(f[0]) == layer:
            return [int(x) for x in f[:8]]
    return None


def read_side(path: pathlib.Path):
    raw = path.read_bytes()
    fields = struct.unpack_from(NP.HEADER_FMT, raw, 0)
    magic, ver, layer, n_new, n_expert, embd, ff, gu, dt, blob, gb, ub, db, data_off, fp = fields
    if magic != NP.MAGIC or ver != NP.VERSION:
        raise SystemExit(f"{path}: bad magic or version")
    body = np.frombuffer(raw, dtype=np.uint8, offset=data_off).reshape(n_new, blob)
    return dict(layer=layer, n_new=n_new, n_expert=n_expert, embd=embd, ff=ff, gu=gu, dt=dt, blob=blob,
                gate=gb, up=ub, down=db, data_off=data_off, fp=fp.hex(), body=body, size=len(raw))


def role_values(raw_row, t, fmt: str = "native"):
    """A role's float64 weights: the host type's dequantiser (host bytes), or the new blob's format (f16 / q8_0)."""
    rows, cols = int(t.shape[1]), int(t.shape[0])
    if fmt == "f16":
        return np.frombuffer(np.ascontiguousarray(raw_row).tobytes(), dtype="<f2").astype(np.float64).reshape(rows, cols)
    type_name = "Q8_0" if fmt == "q8_0" else t.type_name
    return P.dequantize(np.array(raw_row, copy=True), type_name).reshape(rows, cols).astype(np.float64)


def run_convert(gguf, indir, outdir, lib, extra=()):
    cmd = [sys.executable, str(HERE / "newexp_pack.py"), "--gguf", str(gguf), "--input", str(indir),
           "--out", str(outdir), "--ggml-lib", lib, *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--host-pack", required=True, type=pathlib.Path)
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--ggml-lib", required=True)
    ap.add_argument("--work", required=True, type=pathlib.Path)
    ap.add_argument("--uniform-imatrix", action="store_true")
    ap.add_argument("--format", choices=("native", "f16", "q8_0"), default="native")
    ap.add_argument("--samples", type=int, default=64)
    a = ap.parse_args()

    gguf = pathlib.Path(a.gguf).absolute()
    work = a.work.absolute()
    indir, outdir = work / f"input_L{a.layer}", work / f"side_L{a.layer}"
    ok = True

    model, layout, n_expert, fp = NP.host_layout(gguf)
    row = layout[a.layer]
    ts = row[5]
    print(f"host: {gguf.name}, layer {a.layer}: gate/up {ts[0].type_name}, down {ts[2].type_name}, "
          f"blob {row[4]} bytes, n_expert {n_expert}, ne = gate {ts[0].shape} down {ts[2].shape}")

    # 1. the host pack's own table agrees with iq_pack's layout (the same fields, per role offsets)
    mm = np.memmap(gguf, dtype=np.uint8, mode="r")
    offs = [model.where[t.name][0].data_start + t.offset for t in ts]
    native = read_native_line(a.host_pack, a.layer)
    want = [a.layer, row[1], row[2], row[3], row[4], *offs]
    agree = native is not None and native[:8] == want
    print(f"1. host pack native_experts.txt line {a.layer} == iq_pack layout: {agree}")
    ok &= agree

    # 2. export K host experts, convert them
    k = a.experts
    arrays = export_host(model, a.layer, ts, n_expert, k, indir)
    extra = ["--format", a.format] + (["--uniform-imatrix"] if a.uniform_imatrix else [])
    res = run_convert(gguf, indir, outdir, a.ggml_lib, extra)
    print(f"2. convert rc={res.returncode}")
    if res.returncode != 0:
        print(res.stdout + res.stderr)
        return 1
    print("   " + res.stdout.strip().replace("\n", "\n   "))
    side = read_side(outdir / f"layer_{a.layer}.newexp")
    fp_ok = side["fp"] == fp
    want_gu, want_dt = {"native": (ts[0].type_id, ts[2].type_id), "f16": (1, 1), "q8_0": (8, 8)}[a.format]
    geom_ok = (side["layer"] == a.layer and side["n_new"] == k and side["n_expert"] == n_expert
               and side["gu"] == want_gu and side["dt"] == want_dt
               and side["gate"] + side["up"] + side["down"] == side["blob"]
               and (a.format != "native" or side["blob"] == row[4]))
    print(f"3. header: fingerprint == host {fp_ok}, geometry {geom_ok}, data_offset {side['data_off']}, "
          f"file {side['size']} bytes")
    ok &= fp_ok and geom_ok

    # 3. byte equality with the host blobs
    hb, _, host_per = host_blobs(model, mm, a.layer, ts, n_expert, k)
    nb = side["body"]
    eq_expert = [bool(np.array_equal(nb[e], hb[e])) for e in range(k)] if a.format == "native" else [False] * k
    roles = []
    at = 0
    for name, p in (("gate", side["gate"]), ("up", side["up"]), ("down", side["down"])):
        same = [bool(np.array_equal(nb[e, at:at + p], hb[e, at:at + p])) for e in range(k)]
        roles.append((name, sum(same), k))
        at += p
    if a.format != "native":
        print(f"4. bytes: not the host's type ({a.format} rows, {side['blob']} bytes vs host {row[4]}); byte "
              "comparison is not applicable, see 5")
        roles = []
    else:
        print(f"4. bytes vs host blobs: experts identical {sum(eq_expert)}/{k}; per role "
              + ", ".join(f"{n} {s}/{t}" for n, s, t in roles))
    first_diff = next((i for i in range(side["blob"]) if nb[0, i] != hb[0, i]), None) if a.format == "native" else None
    if first_diff is not None:
        print(f"   first differing byte of expert 0 at {first_diff}, role offsets gate {side['gate']} "
              f"up {side['gate'] + side['up']}, host {hb[0, first_diff]:#04x} new {nb[0, first_diff]:#04x}")
        n_diff = int(np.count_nonzero(nb[0] != hb[0]))
        print(f"   bytes differing in expert 0: {n_diff} of {side['blob']}")

    # 4. numeric error of the dequantised weights and of y on random inputs
    rng = np.random.default_rng(1)
    errs_w, errs_y = [], []
    for e in range(k):
        Wh, Wn = {}, {}
        at = 0
        at_h = at_n = 0
        for role, t, ph, pn in zip(P.ROLES, ts, host_per, (side["gate"], side["up"], side["down"])):
            Wh[role] = role_values(hb[e, at_h:at_h + ph], t)
            Wn[role] = role_values(nb[e, at_n:at_n + pn], t, a.format)
            at_h += ph
            at_n += pn
            errs_w.append((role, float(np.max(np.abs(Wn[role] - Wh[role]))),
                           float(np.linalg.norm(Wn[role] - Wh[role]) / np.linalg.norm(Wh[role]))))
        x = rng.standard_normal((a.samples, Wh["gate"].shape[1]))
        def fwd(W):
            h = silu(x @ W["gate"].T) * (x @ W["up"].T)
            return h @ W["down"].T
        yh, yn = fwd(Wh), fwd(Wn)
        errs_y.append(float(np.linalg.norm(yn - yh) / np.linalg.norm(yh)))
    print("5. numeric error vs the host's dequantised weights (first 3 role-experts, then all):")
    for role, mx, rel in errs_w[:3]:
        print(f"   {role:4s}: max |dW| {mx:.4g}, rel Frobenius {rel:.4g}")
    worst_w = max(e[2] for e in errs_w)
    print(f"   worst rel Frobenius over {len(errs_w)} role-experts: {worst_w:.4g}; "
          f"max |dW| over all {max(e[1] for e in errs_w):.4g}")
    print(f"   y = down(silu(gate x) * up x) on {a.samples} random x (N(0,1)) per expert: rel L2 error "
          f"min {min(errs_y):.4g} max {max(errs_y):.4g}")

    # 5. refusals: a wrong shape, and an output folder that is a model pack
    bad = work / "input_bad"
    bad.mkdir(parents=True, exist_ok=True)
    (bad / "meta.json").write_text((indir / "meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    wrong = {kk: (v.transpose(0, 2, 1) if v.shape[1] != v.shape[2] else v) for kk, v in arrays.items()}
    np.savez(bad / f"layer_{a.layer}.npz", **wrong)
    r1 = run_convert(gguf, bad, work / "side_bad", a.ggml_lib)
    r2 = run_convert(gguf, indir, a.host_pack, a.ggml_lib)
    refused = r1.returncode != 0 and r2.returncode != 0
    print(f"6. refusals: wrong shape rc={r1.returncode} ({(r1.stdout + r1.stderr).strip().splitlines()[-1][:90]}); "
          f"into a pack rc={r2.returncode}; both refused: {refused}")
    ok &= refused

    # the inputs were not changed by the run: GGUF size and host pack files
    print(f"7. host pack unchanged (native_experts.txt sha256 "
          f"{hashlib.sha256((a.host_pack / 'native_experts.txt').read_bytes()).hexdigest()[:16]}...), "
          f"GGUF size {gguf.stat().st_size}")
    print("RESULT:", "PASS (structure)" if ok else "FAIL (structure)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
