#!/usr/bin/env python3
"""QDH phase 2, step M4: the CPU reference for the engine's extra MoE row (src/qdh/row.cpp, include/strata/qdh/row.hpp).

For host MoE inputs x (rows of width H, the host's n_embd), the host's routed part r of its MoE output and the host's row bo,
the engine's prompt hook does (METHOD-qdh-phase2.md section 1, one fixed QFN expert):

    q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean              width Q  (QFN n_embd)
    ye     = QFN expert(q) = (silu(q @ gate.T) * (q @ up.T)) @ down.T       the expert read from QFN's own pack
    y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean             width H
    bo    += g * (y - r)                    (g = 0: bo is left alone, nothing is computed)

`r` is the host's routed part: the same combine of the same routed experts with a zero shared row.  `y` alone (without
the routed part) is what --out writes when no routed part is given.

The spec is the same text file the engine reads (key value per line, '#' comments; relative paths are taken from the spec's
directory):

    host_layer 17            the host layer whose MoE output gets the row
    qfn_layer 12             QFN layer of the expert (its line in native_experts.txt)
    qfn_expert 37            expert index in that layer
    qfn_n_embd 2560          QFN residual width (checked against the pack's blob size)
    qfn_n_ff 640             QFN expert FFN width (checked against the pack's blob size)
    qfn_n_expert 512         experts per QFN layer (checked against the pack's header)
    weight 0.25              g, in [0, 1]
    qfn_pack /path/dir       directory with native_experts.txt
    qfn_shard_dir /path/dir  directory with the GGUF shards the pack names (optional; default qfn_pack)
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
Reading QFN's bytes for K-quant types needs gguf-py: STRATA_GGUF_PY (default: the expert_probe.py path).  F32 and F16 need nothing.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np

GGUF_PY = os.environ.get("STRATA_GGUF_PY", "/home/Projects/Strata/third_party/llama.cpp/gguf-py")
GGML_F32, GGML_F16 = 0, 1
PLAIN = {GGML_F32: (1, 4, "<f4"), GGML_F16: (1, 2, "<f2")}   # ggml type -> (block elems, bytes per block, numpy dtype)

KEYS_INT = ("host_layer", "qfn_layer", "qfn_expert", "qfn_n_embd", "qfn_n_ff", "qfn_n_expert")
KEYS_PATH_REQ = ("qfn_pack", "fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean")
KEYS_ALL = KEYS_INT + ("weight", "qfn_shard_dir") + KEYS_PATH_REQ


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
    s = {k: int(kv[k]) for k in KEYS_INT}
    s["weight"] = float(kv["weight"])
    if not np.isfinite(s["weight"]) or not (0.0 <= s["weight"] <= 1.0):
        raise ValueError("weight must be a number in [0, 1]")
    if min(s["qfn_n_embd"], s["qfn_n_ff"], s["qfn_n_expert"]) <= 0 or s["host_layer"] < 0 or s["qfn_layer"] < 0:
        raise ValueError("the spec's layers or widths are out of range")

    def resolve(p: str) -> str:
        return p if is_absolute(p) else os.path.join(base, p)

    for k in KEYS_PATH_REQ + ("qfn_shard_dir",):
        if k in kv:
            s[k] = resolve(kv[k])
    s.setdefault("qfn_shard_dir", "")
    if not s["qfn_shard_dir"]:
        s["qfn_shard_dir"] = s["qfn_pack"]
    if not (0 <= s["qfn_expert"] < s["qfn_n_expert"]):
        raise ValueError("qfn_expert is out of range")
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


def pack_line(pack_dir: str, layer: int, n_expert: int) -> dict:
    """The line of native_experts.txt for `layer`: formats, blob size, and per role (gate, up, down) the offset of expert 0 and
    the shard that holds it.  Same columns and header rules as src/qdh/row.cpp (read_pack_line, check_pack_header)."""
    found = None
    with open(os.path.join(pack_dir, "native_experts.txt")) as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("#"):
                tag = "# strata native experts v"
                if line.startswith(tag):
                    version = int(line[len(tag):].split(":")[0].split()[0])
                    if version == 5 or version > 7:   # expert_layout.cpp: v5 is another engine's Hadamard pack, above 7 is newer
                        raise ValueError("native_experts.txt is v%d; this reader takes the plain packs up to v4" % version)
                    if version >= 6 or "expert_embd " in line:   # v6/v7 are latent packs
                        raise ValueError("native_experts.txt is a latent pack (expert_embd in its header)")
                if "(n_expert " in line:
                    have = int(line.split("(n_expert ", 1)[1].split(")", 1)[0])
                    if have != n_expert:
                        raise ValueError("native_experts.txt has %d experts per layer, the spec says %d" % (have, n_expert))
                continue
            if not line:
                continue
            fields = line.split()
            if int(fields[0]) != layer:
                continue
            if found is not None:
                raise ValueError("native_experts.txt names layer %d twice" % layer)
            if len(fields) < 9:
                raise ValueError("layer %d line has no gate/up/down offsets and shard column" % layer)
            if len(fields) > 9:
                raise ValueError("layer %d line has more columns than this reader knows" % layer)
            gt, dt, off, blob, go, uo, do = (int(x) for x in fields[1:8])
            parts = fields[8].split(",")
            if len(parts) == 1:
                parts = parts * 3
            if len(parts) != 3 or any(p == "" for p in parts):
                raise ValueError("layer %d: the shard column must name the shard (or gate,up,down, no empty field)" % layer)
            found = {"gu": gt, "dt": dt, "blob": blob, "off": [go, uo, do], "shard": parts}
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


def load_row(spec: dict, host_n_embd: int) -> dict:
    """Everything the row needs: the maps and the expert (gate [F, Q], up [F, Q], down [Q, F] float32)."""
    H, Q, F = host_n_embd, spec["qfn_n_embd"], spec["qfn_n_ff"]
    L = pack_line(spec["qfn_pack"], spec["qfn_layer"], spec["qfn_n_expert"])
    gate_row, down_row = row_size(L["gu"], Q), row_size(L["dt"], F)
    role_bytes = [F * gate_row, F * gate_row, Q * down_row]
    if 2 * role_bytes[0] + role_bytes[2] != L["blob"]:
        raise ValueError("layer %d blob is %d B but n_embd %d / n_ff %d make %d B (wrong spec shape)"
                         % (spec["qfn_layer"], L["blob"], Q, F, 2 * role_bytes[0] + role_bytes[2]))
    e = spec["qfn_expert"]
    roles = []
    for r in range(3):
        path = os.path.join(spec["qfn_shard_dir"], L["shard"][r])
        at = L["off"][r] + e * role_bytes[r]
        raw = np.fromfile(path, dtype=np.uint8, count=role_bytes[r], offset=at)
        if raw.size != role_bytes[r]:
            raise ValueError("short read of role %d of layer %d expert %d in %s" % (r, spec["qfn_layer"], e, path))
        if r < 2:
            roles.append(dequant(raw, L["gu"], F, Q))
        else:
            roles.append(dequant(raw, L["dt"], Q, F))
    return {
        "H": H, "Q": Q, "F": F, "gate": roles[0], "up": roles[1], "down": roles[2],
        "fwd_W": load_npy(spec["fwd_W"], (H, Q)), "fwd_in": load_npy(spec["fwd_in_mean"], (H,)),
        "fwd_out": load_npy(spec["fwd_out_mean"], (Q,)), "bwd_W": load_npy(spec["bwd_W"], (Q, H)),
        "bwd_in": load_npy(spec["bwd_in_mean"], (Q,)), "bwd_out": load_npy(spec["bwd_out_mean"], (H,)),
        "g": np.float32(spec["weight"]),
    }


def silu(z: np.ndarray) -> np.ndarray:
    return z / (np.float32(1.0) + np.exp(-z))


def row_y(R: dict, x: np.ndarray) -> np.ndarray:
    """y (unweighted) for x [n, H] (float32): the map, the expert, the map back."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, R["H"])
    q = (x - R["fwd_in"]) @ R["fwd_W"] + R["fwd_out"]
    h = silu(q @ R["gate"].T) * (q @ R["up"].T)
    ye = h @ R["down"].T
    return ((ye - R["bwd_in"]) @ R["bwd_W"] + R["bwd_out"]).astype(np.float32)


def apply_row(R: dict, x: np.ndarray, routed: np.ndarray, bo: np.ndarray) -> np.ndarray:
    """What the engine leaves in the host's row: bo + g * (y - routed).  g = 0: bo unchanged (no compute, no add)."""
    bo = np.asarray(bo, dtype=np.float32)
    if R["g"] == 0.0:
        return bo.copy()
    y = row_y(R, x)
    routed = np.asarray(routed, dtype=np.float32).reshape(y.shape)
    return (bo + R["g"] * (y - routed)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------------
def selftest() -> None:
    rng = np.random.default_rng(7)
    H, Q, F, NE = 8, 12, 6, 4                    # tiny shapes; the real ones come from the spec
    with tempfile.TemporaryDirectory(prefix="qdh_row_selftest_") as tmp:
        # the expert bytes: F32 gate [NE, F, Q], up [NE, F, Q], down [NE, Q, F], written as the GGUF shards hold them
        gate = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
        up = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
        down = rng.standard_normal((NE, Q, F)).astype(np.float32) * 0.5
        # form 1: one shard with the three roles back to back (offsets 0, gate bytes, gate + up bytes)
        g_bytes, d_bytes = gate.size * 4, down.size * 4
        shard1 = os.path.join(tmp, "one.gguf")
        with open(shard1, "wb") as f:
            f.write(gate.astype("<f4").tobytes()); f.write(up.astype("<f4").tobytes()); f.write(down.astype("<f4").tobytes())
        # form 2: the three roles in three shards (the "gate,up,down" column)
        names = ["g.gguf", "u.gguf", "d.gguf"]
        for nm, arr in zip(names, (gate, up, down)):
            with open(os.path.join(tmp, nm), "wb") as f:
                f.write(arr.astype("<f4").tobytes())
        blob = 2 * (F * Q * 4) + Q * F * 4
        with open(os.path.join(tmp, "native_experts.txt"), "w") as f:
            f.write("# strata native experts v4: test pack (n_expert %d)\n" % NE)
            f.write("0 0 0 0 %d 0 %d %d one.gguf\n" % (blob, g_bytes, g_bytes + g_bytes))
            f.write("1 0 0 0 %d 0 0 0 g.gguf,u.gguf,d.gguf\n" % blob)   # layer 1 offsets: the three files start at 0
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

        def write_spec(name: str, layer: int, expert: int, weight: float, n_expert: int = NE) -> str:
            p = os.path.join(tmp, name)
            lines = ["host_layer 3", "qfn_layer %d" % layer, "qfn_expert %d" % expert, "qfn_n_embd %d" % Q,
                     "qfn_n_ff %d" % F, "qfn_n_expert %d" % n_expert, "weight %r" % weight, "qfn_pack %s" % tmp]
            lines += ["%s %s.npy" % (k, k) for k in maps]
            with open(p, "w") as f:
                f.write("\n".join(lines) + "\n")
            return p

        def edit(path: str, old: str, new: str) -> str:
            with open(path) as f:
                txt = f.read()
            assert txt.count(old) == 1, old
            with open(path, "w") as f:
                f.write(txt.replace(old, new))
            return path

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

        # (c) g = 0: the host row is unchanged, bit for bit
        R0 = load_row(load_spec(write_spec("s0.txt", 0, 2, 0.0)), H)
        out0 = apply_row(R0, x, routed, host)
        assert np.array_equal(out0, host), "g = 0 changed the row"
        print("ok  g = 0: the host row is bit-identical")

        # (d) a map of the wrong dtype is refused
        np.save(os.path.join(tmp, "bad_fwd.npy"), maps["fwd_W"].astype(np.float64))
        spb = edit(write_spec("sb.txt", 0, 2, 0.5), "fwd_W fwd_W.npy", "fwd_W bad_fwd.npy")
        try:
            load_row(load_spec(spb), H)
            raise AssertionError("a float64 map was accepted")
        except ValueError as e:
            print("ok  float64 map refused: %s" % str(e)[:90])

        # (e) a wrong spec shape (n_ff) is refused by the blob size
        spw = edit(write_spec("sw.txt", 0, 2, 0.5), "qfn_n_ff %d" % F, "qfn_n_ff %d" % (F + 2))
        try:
            load_row(load_spec(spw), H)
            raise AssertionError("a wrong n_ff was accepted")
        except ValueError as e:
            print("ok  wrong n_ff refused: %s" % str(e)[:90])

        # (f) a spec expert count that the pack's header does not give is refused
        spn = write_spec("sn.txt", 0, 2, 0.5, n_expert=NE + 1)
        try:
            load_row(load_spec(spn), H)
            raise AssertionError("a wrong n_expert was accepted")
        except ValueError as e:
            print("ok  wrong n_expert refused: %s" % str(e)[:90])

        # (g) g outside [0, 1] is refused
        try:
            load_spec(write_spec("sg.txt", 0, 2, 1.5))
            raise AssertionError("g = 1.5 was accepted")
        except ValueError as e:
            print("ok  g = 1.5 refused: %s" % str(e)[:90])
    print("row_ref selftest OK")


def main() -> int:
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
    print("layer %d -> QFN layer %d expert %d, g = %g; rows %d, width %d" % (
        sp["host_layer"], sp["qfn_layer"], sp["qfn_expert"], sp["weight"], x.reshape(-1, H).shape[0], H))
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
