"""Tests for tools/make_lora_fixture.py: the synthetic PEFT folders and LoRA GGUF files it writes have the key names,
shapes, alpha, rank and refusal cases the loader expects, and the same seed gives the same bytes.  The files are read
back here with a small reader of their own (the JSON header of a safetensors file, the header of a GGUF file), so this
test does not depend on the engine.  No GPU, no build, no downloads.

    python -m unittest tools.test_make_lora_fixture
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_lora_fixture as fx  # noqa: E402


def read_safetensors(path: Path) -> dict:
    """name -> (dtype, shape, byte count) from the JSON header; also checks the offsets tile the data exactly."""
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    data_len = len(raw) - 8 - hlen
    spans = []
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        s, e = info["data_offsets"]
        out[name] = (info["dtype"], info["shape"], e - s)
        spans.append((s, e))
    spans.sort()
    pos = 0
    for s, e in spans:
        if s != pos:
            raise AssertionError(f"gap or overlap at byte {s} (expected {pos})")
        pos = e
    if pos != data_len:
        raise AssertionError(f"data is {data_len} bytes, the header covers {pos}")
    return out


def read_gguf(path: Path):
    """(kv dict of str/float values, tensors: name -> (dims in GGUF order, type))."""
    raw = path.read_bytes()
    pos = 0

    def u32():
        nonlocal pos
        (v,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        return v

    def u64():
        nonlocal pos
        (v,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        return v

    def text():
        nonlocal pos
        n = u64()
        s = raw[pos:pos + n].decode("utf-8")
        pos += n
        return s

    magic, version = u32(), u32()
    if magic != 0x46554747 or version != 3:
        raise AssertionError("not a GGUF v3 file")
    n_tensors, n_kv = u64(), u64()
    kv = {}
    for _ in range(n_kv):
        key = text()
        vtype = u32()
        if vtype == 8:
            kv[key] = text()
        elif vtype == 6:
            (kv[key],) = struct.unpack_from("<f", raw, pos)
            pos += 4
        else:
            raise AssertionError(f"unexpected kv type {vtype} for {key}")
    tensors = {}
    for _ in range(n_tensors):
        name = text()
        dims = [u64() for _ in range(u32())]
        ttype = u32()
        u64()   # offset
        tensors[name] = (dims, ttype)
    return kv, tensors


class PeftFolder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_keys_shapes_and_config(self):
        folder = fx.make_peft(self.dir / "q4", 8, 16.0, 1, [0, 3])
        cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["r"], cfg["lora_alpha"], cfg["use_rslora"], cfg["use_dora"]), (8, 16.0, False, False))
        t = read_safetensors(folder / "adapter_model.safetensors")
        pre = "base_model.model.model.layers."
        # layer 3 is full attention (QSA); layer 0 is GDN; every layer has the shared expert
        self.assertEqual(t[pre + "3.self_attn.q_proj.lora_A.weight"], ("F32", [8, 2048], 8 * 2048 * 4))
        self.assertEqual(t[pre + "3.self_attn.q_proj.lora_B.weight"], ("F32", [8192, 8], 8192 * 8 * 4))
        self.assertEqual(t[pre + "0.linear_attn.in_proj_qkv.lora_A.weight"][1], [8, 2048])
        self.assertEqual(t[pre + "0.linear_attn.in_proj_qkv.lora_B.weight"][1], [8192, 8])
        self.assertEqual(t[pre + "0.linear_attn.in_proj_a.lora_B.weight"][1], [32, 8])
        self.assertEqual(t[pre + "0.mlp.shared_expert.down_proj.lora_B.weight"][1], [2048, 8])
        self.assertNotIn(pre + "3.linear_attn.in_proj_qkv.lora_A.weight", t)
        self.assertNotIn(pre + "0.self_attn.q_proj.lora_A.weight", t)
        # layer 3: 4 QSA + 3 shared = 7 modules; layer 0: 5 GDN (qkv, z, a, b, out) + 3 shared = 8 modules; x 2 tensors
        self.assertEqual(len(t), 2 * (7 + 8))

    def test_rslora_flag_and_layers(self):
        folder = fx.make_peft(self.dir / "rs", 8, 16.0, 1, [0], rslora=True)
        cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg["use_rslora"])
        t = read_safetensors(folder / "adapter_model.safetensors")
        self.assertTrue(all(k.startswith("base_model.model.model.layers.0.") for k in t))

    def test_same_seed_same_bytes_other_seed_differs(self):
        a = fx.make_peft(self.dir / "a", 4, 8.0, 7, [0])
        b = fx.make_peft(self.dir / "b", 4, 8.0, 7, [0])
        c = fx.make_peft(self.dir / "c", 4, 8.0, 8, [0])
        self.assertEqual((a / "adapter_model.safetensors").read_bytes(), (b / "adapter_model.safetensors").read_bytes())
        self.assertNotEqual((a / "adapter_model.safetensors").read_bytes(), (c / "adapter_model.safetensors").read_bytes())

    def test_bad_cases_write_their_refusal(self):
        cases = {
            "router": "mlp.gate.lora_A.weight",
            "expert": "mlp.experts.gate_up_proj.lora_A.weight",
            "embed": "model.embed_tokens.lora_A.weight",
            "mtp": "mtp.layers.0.self_attn.q_proj.lora_A.weight",
            "unknown": "mlp.shared_expert_gate.lora_A.weight",
        }
        for bad, key in cases.items():
            with self.subTest(bad=bad):
                folder = fx.make_peft(self.dir / bad, 8, 16.0, 1, [0, 3], bad=bad)
                self.assertTrue(any(k.endswith(key) for k in read_safetensors(folder / "adapter_model.safetensors")))
        dora = fx.make_peft(self.dir / "dora", 8, 16.0, 1, [0], bad="dora")
        self.assertTrue(json.loads((dora / "adapter_config.json").read_text())["use_dora"])
        mts = fx.make_peft(self.dir / "mts", 8, 16.0, 1, [0], bad="modules_to_save")
        self.assertEqual(json.loads((mts / "adapter_config.json").read_text())["modules_to_save"], ["lm_head"])
        shape = fx.make_peft(self.dir / "shape", 8, 16.0, 1, [0], bad="shape")
        t = read_safetensors(shape / "adapter_model.safetensors")
        self.assertEqual(t["base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight"][1], [8, 2049])
        r0 = fx.make_peft(self.dir / "r0", 8, 16.0, 1, [0], bad="rank0")
        t = read_safetensors(r0 / "adapter_model.safetensors")
        self.assertEqual(t["base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight"][1], [0, 2048])
        arch = fx.make_peft(self.dir / "arch", 8, 16.0, 1, [0], bad="arch")
        self.assertIn("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                      read_safetensors(arch / "adapter_model.safetensors"))


class GgufFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_header_and_names(self):
        path = fx.write_gguf(self.dir / "a.gguf", 8, 16.0, 1, [0, 3])
        kv, tensors = read_gguf(path)
        self.assertEqual(kv["general.type"], "adapter")
        self.assertEqual(kv["adapter.type"], "lora")
        self.assertEqual(kv["general.architecture"], "qwen4exp")
        self.assertEqual(kv["adapter.lora.alpha"], 16.0)
        # GGUF order: lora_a is [in, r], lora_b is [r, out]
        self.assertEqual(tensors["blk.3.attn_q.weight.lora_a"], ([2048, 8], 0))
        self.assertEqual(tensors["blk.3.attn_q.weight.lora_b"], ([8, 8192], 0))
        self.assertEqual(tensors["blk.0.attn_qkv.weight.lora_b"], ([8, 8192], 0))
        self.assertEqual(tensors["blk.0.ssm_alpha.weight.lora_b"], ([8, 32], 0))
        self.assertEqual(tensors["blk.0.ffn_down_shexp.weight.lora_a"], ([512, 8], 0))
        self.assertEqual(len(tensors), 2 * (7 + 8))

    def test_bad_cases(self):
        kv, tensors = read_gguf(fx.write_gguf(self.dir / "arch.gguf", 8, 16.0, 1, [0], bad="arch"))
        self.assertEqual(kv["general.architecture"], "qwen35moe")
        _, t = read_gguf(fx.write_gguf(self.dir / "router.gguf", 8, 16.0, 1, [0], bad="router"))
        self.assertIn("blk.0.ffn_gate_inp.weight.lora_a", t)
        _, t = read_gguf(fx.write_gguf(self.dir / "expert.gguf", 8, 16.0, 1, [0], bad="expert"))
        self.assertIn("blk.0.ffn_down_exps.weight.lora_a", t)
        _, t = read_gguf(fx.write_gguf(self.dir / "mtp.gguf", 8, 16.0, 1, [0], bad="mtp"))
        self.assertIn("blk.40.attn_q.weight.lora_a", t)
        _, t = read_gguf(fx.write_gguf(self.dir / "embed.gguf", 8, 16.0, 1, [0], bad="embed"))
        self.assertIn("token_embd.weight.lora_a", t)


class Command(unittest.TestCase):
    def test_refuses_bad_combinations(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                fx.main(["--format", "gguf", "--out", str(Path(d) / "x.gguf"), "--bad", "dora"])
            self.assertIn("use --format peft", err.getvalue())

    def test_writes_a_folder(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(fx.main(["--format", "peft", "--out", str(Path(d) / "f"), "--rank", "4", "--alpha", "8"]), 0)
            self.assertTrue((Path(d) / "f" / "adapter_model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
