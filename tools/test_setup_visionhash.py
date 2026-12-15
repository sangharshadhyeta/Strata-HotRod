"""#16: the vision helper is compiled from llama.cpp's vocabulary code, which setup patches (patch_llama_cpp: the
pre-tokenizer "qwen4" -> "qwen35").  A helper compiled before the patch existed has the same tools/vision sources, so
setup counted it as up to date and never rebuilt it ("unknown pre-tokenizer type: 'qwen4'").  The helper's fingerprint
now includes the patch text; the engine's does not change.

    python tools/test_setup_visionhash.py

Only the standard library and temporary files are used; no GPU, model or network is needed.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class VisionFingerprint(unittest.TestCase):
    def test_vision_hash_follows_the_llama_patch(self):
        a = setup.source_hash(setup.VISION_SOURCES)
        with mock.patch.object(setup, "LLAMA_PATCH", ("x", "y")):
            b = setup.source_hash(setup.VISION_SOURCES)
        self.assertNotEqual(a, b, "a changed llama.cpp patch must make setup compile the helper again")

    def test_engine_hash_does_not(self):
        a = setup.source_hash(setup.ENGINE_SOURCES)
        with mock.patch.object(setup, "LLAMA_PATCH", ("x", "y")):
            b = setup.source_hash(setup.ENGINE_SOURCES)
        self.assertEqual(a, b, "the engine is not built from the patched file: no engine rebuild for everyone")

    def test_helper_built_before_the_patch_is_stale(self):
        # the fingerprint a helper built before this change stored: the commit and the tools/vision files only
        import hashlib
        h = hashlib.sha256(setup.LLAMA_CPP_COMMIT.encode())
        base = ROOT / "tools/vision"
        for f in sorted(x for x in base.rglob("*") if x.is_file()):
            h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
        old = h.hexdigest()[:16]
        self.assertNotEqual(old, setup.source_hash(setup.VISION_SOURCES))

    def test_the_patch_is_what_patch_llama_cpp_writes(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "src" / "llama-vocab.cpp"
            f.parent.mkdir()
            f.write_text("x\n    " + setup.LLAMA_PATCH[0] + "\ny\n", encoding="utf-8")
            setup.patch_llama_cpp(Path(t))
            self.assertIn('tokenizer_pre == "qwen4"', f.read_text(encoding="utf-8"))
            once = f.read_text(encoding="utf-8")
            setup.patch_llama_cpp(Path(t))                      # idempotent
            self.assertEqual(once, f.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
