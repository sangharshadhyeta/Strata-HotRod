#!/usr/bin/env python3
"""Unit test for tools/mtp_rt_patch_prefc.py on a tiny synthetic MTP runtime dir.  Run: python3 tools/test_mtp_rt_patch_prefc.py"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_rt_patch_prefc as patch_mod   # noqa: E402

F32 = np.dtype("<f4")


def make_rt(root: Path, norm_kind: str = "f32", omit: str | None = None) -> Path:
    """a synthetic dir with the layout tools/mtp_rt_any.py writes: dense.bin + dense.txt, experts.bin/.txt, draft_vocab.bin."""
    src = root / "src"
    src.mkdir()
    tensors = [
        ("fc_embedding.weight", "q8_0", 1, 34, np.arange(34, dtype=np.uint8).tobytes()),
        ("pre_fc_norm_embedding.weight", norm_kind, 1, 4, np.array([0.5, 0.25, -0.125, 0.0], dtype=F32).tobytes()),
        ("pre_fc_norm_hidden.weight", "f32", 1, 4, np.array([2.0, -1.0, 0.75, 3.5], dtype=F32).tobytes()),
        ("self_attn.q_norm.weight", "f32", 1, 4, np.array([9.0, 9.0, 9.0, 9.0], dtype=F32).tobytes()),
        ("self_attn.k_norm.weight", "f32", 1, 4, np.array([-7.0, 1.5, 0.0, 2.0], dtype=F32).tobytes()),
    ]
    lines, blob, off = [], bytearray(), 0
    for name, kind, rows, cols, raw in tensors:
        if name == omit:
            continue
        pad = (-off) % 256
        blob += b"\0" * pad
        off += pad
        blob += raw
        lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
        off += len(raw)
    (src / "dense.bin").write_bytes(bytes(blob))
    (src / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (src / "experts.bin").write_bytes(bytes(range(256)) * 64)
    (src / "experts.txt").write_text("format native\nn_expert 2\n", encoding="utf-8")
    (src / "draft_vocab.bin").write_bytes(b"vocab-bytes")
    return src


def read_f32(dense: Path, offset: int, n: int) -> np.ndarray:
    with open(dense, "rb") as f:
        f.seek(offset)
        return np.frombuffer(f.read(n * F32.itemsize), dtype=F32)


class PatchPrefcTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def offsets(self, src: Path) -> dict[str, tuple[int, int]]:
        return {n: (e["offset"], e["bytes"]) for n, e in patch_mod.parse_dense_txt(src / "dense.txt").items()}

    def test_only_enorm_hnorm_change(self) -> None:
        src = make_rt(self.root)
        dst = self.root / "dst"
        report = patch_mod.patch(src, dst)
        self.assertTrue(any("pre_fc_norm_embedding.weight" in r and "mean" in r for r in report))
        self.assertTrue(any("pre_fc_norm_hidden.weight" in r and "mean" in r for r in report))
        src_dense, dst_dense = (src / "dense.bin").read_bytes(), (dst / "dense.bin").read_bytes()
        self.assertEqual(len(src_dense), len(dst_dense))
        for name, (off, nbytes) in self.offsets(src).items():
            changed = src_dense[off:off + nbytes] != dst_dense[off:off + nbytes]
            self.assertEqual(changed, name in patch_mod.PREFC_NORMS, name)
        n = 4
        self.assertTrue(np.array_equal(read_f32(dst / "dense.bin", self.offsets(src)["pre_fc_norm_embedding.weight"][0], n),
                                       np.array([1.5, 1.25, 0.875, 1.0], dtype=F32)))
        self.assertTrue(np.array_equal(read_f32(dst / "dense.bin", self.offsets(src)["pre_fc_norm_hidden.weight"][0], n),
                                       np.array([3.0, 0.0, 1.75, 4.5], dtype=F32)))

    def test_small_files_copied_and_experts_linked(self) -> None:
        src = make_rt(self.root)
        dst = self.root / "dst"
        patch_mod.patch(src, dst)
        self.assertEqual((dst / "dense.txt").read_text(), (src / "dense.txt").read_text())
        self.assertEqual((dst / "experts.txt").read_text(), (src / "experts.txt").read_text())
        self.assertEqual((dst / "draft_vocab.bin").read_bytes(), b"vocab-bytes")
        self.assertTrue((dst / "experts.bin").is_symlink())
        self.assertEqual((dst / "experts.bin").resolve(), (src / "experts.bin").resolve())
        self.assertEqual(len((src / "dense.bin").read_bytes()), len((dst / "dense.bin").read_bytes()))

    def test_source_untouched(self) -> None:
        src = make_rt(self.root)
        before = (src / "dense.bin").read_bytes()
        patch_mod.patch(src, self.root / "dst")
        self.assertEqual((src / "dense.bin").read_bytes(), before)

    def test_refuses_existing_destination(self) -> None:
        src = make_rt(self.root)
        dst = self.root / "dst"
        dst.mkdir()
        (dst / "keep.txt").write_text("mine", encoding="utf-8")
        with self.assertRaises(patch_mod.PatchError):
            patch_mod.patch(src, dst)
        self.assertEqual((dst / "keep.txt").read_text(encoding="utf-8"), "mine")
        self.assertFalse((dst / "dense.bin").exists())

    def test_missing_norm_leaves_no_destination(self) -> None:
        src = make_rt(self.root, omit="pre_fc_norm_hidden.weight")
        dst = self.root / "dst"
        with self.assertRaises(patch_mod.PatchError):
            patch_mod.patch(src, dst)
        self.assertFalse(dst.exists())

    def test_non_f32_norm_refused(self) -> None:
        src = make_rt(self.root, norm_kind="bf16")
        with self.assertRaises(patch_mod.PatchError):
            patch_mod.patch(src, self.root / "dst")
        self.assertFalse((self.root / "dst").exists())

    def test_main_exit_codes(self) -> None:
        src = make_rt(self.root)
        self.assertEqual(patch_mod.main(["--src", str(src), "--dst", str(self.root / "ok")]), 0)
        self.assertEqual(patch_mod.main(["--src", str(src), "--dst", str(self.root / "ok")]), 1)


if __name__ == "__main__":
    unittest.main()
