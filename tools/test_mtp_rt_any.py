#!/usr/bin/env python3
"""Tests for tools/mtp_rt_any.py --layout qwen4 on a tiny synthetic Qwen4 MTP sidecar (blk.40.*): the routed experts are written
in the file's own type (Q8_0, Q4_K), byte for byte, with experts.txt naming the types and the blob size from the type's block
geometry; a file whose gate/up types differ, or whose expert type the engine's grouped kernel does not take, is refused; the
dense Q4_K tensors are converted and listed in conversions.json.  Needs gguf-py (STRATA_GGUF_PY, or the vendored copy).

    python3 tools/test_mtp_rt_any.py          (or: python -m unittest tools.test_mtp_rt_any)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
TOOL = TOOLS / "mtp_rt_any.py"

try:
    import _paths
    _paths.add_gguf_py()
    import gguf
except (ImportError, SystemExit):
    gguf = None

# a tiny sidecar: 256 x 256 experts (the engine's native kernel wants whole 256-value blocks), 2 experts, top 1
N = 256          # hidden width
HC = 4           # hyper-connection streams
HCD = N * HC     # hc_dim
LR = 256         # hc_lr
FF_SH = 256      # shared expert width
H, FF, NE = 256, 256, 2


def block_geometry(qt) -> tuple[int, int]:
    """(values per block, bytes per block) of a ggml type (gguf_reader.BLOCK_GEOMETRY, by name)."""
    from gguf_reader import BLOCK_GEOMETRY
    return BLOCK_GEOMETRY[qt.name]


def raw_blocks(rng: np.random.RandomState, qt, n_values: int) -> np.ndarray:
    """n_values of type qt as random block bytes, with the fp16 scales (Q4_K: d and dmin at 0 and 2; Q8_0: d at 0) set sane so the
    dense conversions dequantize to finite values.  Returns the byte array (blocks, block_bytes)."""
    qk, nb = block_geometry(qt)
    raw = rng.randint(0, 256, (n_values // qk, nb)).astype(np.uint8)
    one = np.array([0.02 if qt.name == "Q8_0" else 1.0], dtype="<f2").view(np.uint8)
    if qt.name == "Q4_K":
        raw[:, 0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
        raw[:, 2:4] = np.array([1.0], dtype="<f2").view(np.uint8)
    elif qt.name == "Q8_0":
        raw[:, 0:2] = one
    return raw


def bytes_shape(ne: list[int], qt) -> tuple[int, ...]:
    """numpy shape of the raw bytes of a tensor with GGUF dims ne (ne0 first): the outer dims, then ne0's bytes."""
    qk, nb = block_geometry(qt)
    outer = list(reversed(ne))[:-1]
    return tuple(outer + [ne[0] // qk * nb])


def write_sidecar(path: Path, gu_type, up_type, d_type, seed: int = 1) -> dict[str, np.ndarray]:
    """a Qwen4 MTP sidecar with the experts in the given types; returns the expert raw bytes (for the byte check)."""
    rng = np.random.RandomState(seed)
    w = gguf.GGUFWriter(str(path), "qwen4")
    w.add_uint32("qwen4.expert_used_count", 1)
    Q4 = gguf.GGMLQuantizationType.Q4_K
    F32 = np.float32
    quant_dense = [   # (name, GGUF dims ne0 first) - Q4_K, the file's dense type, converted by the tool
        ("blk.40.nextn.eh_proj.weight", [2 * N, N]),
        ("blk.40.nextn.hc_head_down.weight", [HCD, LR]),
        ("blk.40.nextn.hc_head_up.weight", [LR, HCD]),
        ("blk.40.hc_attn_down_inject.weight", [HCD, LR + HC]),
        ("blk.40.hc_attn_up.weight", [LR, HCD]),
        ("blk.40.hc_ffn_down_inject.weight", [HCD, LR + HC]),
        ("blk.40.hc_ffn_up.weight", [LR, HCD]),
        ("blk.40.attn_q.weight", [N, 2 * N]),
        ("blk.40.attn_k.weight", [N, N]),
        ("blk.40.attn_v.weight", [N, N]),
        ("blk.40.attn_output.weight", [N, N]),
        ("blk.40.ffn_gate_shexp.weight", [N, FF_SH]),
        ("blk.40.ffn_up_shexp.weight", [N, FF_SH]),
        ("blk.40.ffn_down_shexp.weight", [FF_SH, N]),
    ]
    for name, ne in quant_dense:
        raw = raw_blocks(rng, Q4, int(np.prod(ne)))
        w.add_tensor(name, raw, raw_shape=bytes_shape(ne, Q4), raw_dtype=Q4)
    for name, ne in (("blk.40.nextn.enorm.weight", [N]), ("blk.40.nextn.hnorm.weight", [N]),
                     ("blk.40.nextn.hc_head_norm.weight", [HCD]), ("blk.40.hc_attn_norm.weight", [HCD]),
                     ("blk.40.hc_ffn_norm.weight", [HCD]), ("blk.40.attn_q_norm.weight", [N]),
                     ("blk.40.attn_k_norm.weight", [N]), ("blk.40.ffn_gate_inp_shexp.weight", [N])):
        w.add_tensor(name, (1.0 + 0.1 * rng.randn(*list(reversed(ne)))).astype(F32))
    w.add_tensor("blk.40.ffn_gate_inp.weight", rng.randn(NE, N).astype(F32))   # the router: GGUF dims [N, NE]
    expert_raw: dict[str, np.ndarray] = {}
    for name, qt, ne in (("blk.40.ffn_gate_exps.weight", gu_type, [H, FF, NE]),
                         ("blk.40.ffn_up_exps.weight", up_type, [H, FF, NE]),
                         ("blk.40.ffn_down_exps.weight", d_type, [FF, H, NE])):
        raw = rng.randint(0, 256, (int(np.prod(ne)) // block_geometry(qt)[0], block_geometry(qt)[1])).astype(np.uint8)
        expert_raw[name] = raw.reshape(-1)
        w.add_tensor(name, raw, raw_shape=bytes_shape(ne, qt), raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return expert_raw


def run_tool(gguf_path: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), "--layout", "qwen4", "--gguf", str(gguf_path), "--out", str(out)],
                          capture_output=True, text=True)


def parse_kv(path: Path) -> dict[str, str]:
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())


@unittest.skipIf(gguf is None, "gguf-py not found (set STRATA_GGUF_PY)")
class MtpRtAnyExpertTypes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _expert_types(self, gu, d) -> tuple[Path, dict[str, np.ndarray]]:
        src = self.root / "mtp.gguf"
        raw = write_sidecar(src, gu, gu, d)
        return src, raw

    def test_q4k_experts_in_their_own_type(self) -> None:
        Q4 = gguf.GGMLQuantizationType.Q4_K
        src, raw = self._expert_types(Q4, Q4)
        out = self.root / "rt"
        p = run_tool(src, out)
        self.assertEqual(p.returncode, 0, p.stderr)
        kv = parse_kv(out / "experts.txt")
        self.assertEqual(kv["format"], "native")
        self.assertEqual(kv["gu_type"], "12")            # Q4_K
        self.assertEqual(kv["d_type"], "12")
        self.assertEqual((kv["n_expert"], kv["n_embd"], kv["n_ff"], kv["top_k"]), (str(NE), str(H), str(FF), "1"))
        # Q4_K: 144 bytes per 256 values; gate/up rows of H values, down rows of FF values
        gu_row, d_row = H // 256 * 144, FF // 256 * 144
        blob = 2 * FF * gu_row + H * d_row
        self.assertEqual(kv["blob_bytes"], str(blob))
        self.assertEqual(blob, 2 * 256 * 144 + 256 * 144)   # gate + up: 256 rows of 144 B each; down: 256 rows of 144 B: 110,592 B
        self.assertEqual((out / "experts.bin").stat().st_size, NE * blob)
        # the blobs are the GGUF's own bytes, expert by expert: [gate rows | up rows | down rows]
        want = b""
        g = raw["blk.40.ffn_gate_exps.weight"].reshape(NE, FF, gu_row)
        u = raw["blk.40.ffn_up_exps.weight"].reshape(NE, FF, gu_row)
        dn = raw["blk.40.ffn_down_exps.weight"].reshape(NE, H, d_row)
        for e in range(NE):
            want += g[e].tobytes() + u[e].tobytes() + dn[e].tobytes()
        self.assertEqual((out / "experts.bin").read_bytes(), want)

    def test_q8_experts_unchanged_layout(self) -> None:
        Q8 = gguf.GGMLQuantizationType.Q8_0
        src, raw = self._expert_types(Q8, Q8)
        out = self.root / "rt"
        p = run_tool(src, out)
        self.assertEqual(p.returncode, 0, p.stderr)
        kv = parse_kv(out / "experts.txt")
        self.assertEqual((kv["gu_type"], kv["d_type"]), ("8", "8"))
        blob = 2 * FF * (H // 32 * 34) + H * (FF // 32 * 34)      # 208,896 B for 256 x 256
        self.assertEqual(kv["blob_bytes"], str(blob))
        self.assertEqual((out / "experts.bin").read_bytes(), b"".join(
            raw["blk.40.ffn_gate_exps.weight"].reshape(NE, FF, -1)[e].tobytes() + raw["blk.40.ffn_up_exps.weight"].reshape(NE, FF, -1)[e].tobytes()
            + raw["blk.40.ffn_down_exps.weight"].reshape(NE, H, -1)[e].tobytes() for e in range(NE)))

    def test_conversions_listed_with_error(self) -> None:
        Q4 = gguf.GGMLQuantizationType.Q4_K
        src, _ = self._expert_types(Q4, Q4)
        out = self.root / "rt"
        self.assertEqual(run_tool(src, out).returncode, 0)
        conv = json.loads((out / "conversions.json").read_text())
        by_dense = {c["dense"]: c for c in conv}
        # Q4_K projections become Q8_0, the hc mixers bf16; each row is a conversion with its own error
        self.assertEqual(by_dense["fc_embedding.weight"]["from"], "Q4_K")
        self.assertEqual(by_dense["fc_embedding.weight"]["to"], "q8_0")
        self.assertLess(by_dense["fc_embedding.weight"]["max_rel_err"], 0.01)
        self.assertEqual(by_dense["self_attn.q_proj.weight"]["to"], "q8_0")
        self.assertEqual(by_dense["hyper_connection_mixer.input_mix_weight_up.weight"]["to"], "bf16")
        self.assertLess(by_dense["hyper_connection_mixer.input_mix_weight_up.weight"]["max_rel_err"], 0.01)
        for c in conv:
            self.assertTrue(np.isfinite(c["max_abs_err"]) and c["max_abs_err"] >= 0.0, c)
        dense = (out / "dense.txt").read_text().split("\n")
        kinds = {ln.split()[0]: ln.split()[1] for ln in dense if ln}
        self.assertEqual(kinds["self_attn.q_proj.weight"], "q8_0")
        self.assertEqual(kinds["hyper_connection_mixer.input_mix_weight_up.weight"], "bf16")
        self.assertEqual(kinds["pre_fc_norm_hidden.weight"], "f32")

    def test_mixed_gate_up_types_refused(self) -> None:
        Q4, Q8 = gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q8_0
        src = self.root / "mixed.gguf"
        write_sidecar(src, Q4, Q8, Q4)
        p = run_tool(src, self.root / "rt")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("one gate/up type", p.stderr)

    def test_type_the_kernel_does_not_take_refused(self) -> None:
        Q3K = gguf.GGMLQuantizationType.Q3_K     # 11: not in the grouped kernel's gate/up list (iq_kernels.cu STRATA_GU_FMTS)
        src, _ = self._expert_types(Q3K, Q3K)
        p = run_tool(src, self.root / "rt")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not a type the engine's grouped kernel takes", p.stderr)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=2))
