"""serve/test_qwen4_config.py - the Qwen4-35B-A3B "vision" section (arch qwen4exp, 2048-wide): the config's pictures
become --vision for the engine, the same as for Flash-Next, with the Qwen4 files named in the section.

    python -m unittest serve.test_qwen4_config
"""
from __future__ import annotations

import unittest

from serve.server import engine_args


def cfg(**kw):
    base = {"arch": "qwen4exp", "exe": "strata", "args": ["--native", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                                                          "--max-context", "32768", "--prefill", "auto"]}
    base.update(kw)
    return base


# the section as setup writes it for the Qwen3.8 family, with Qwen4's picture reader (Unsloth's mmproj-BF16.gguf,
# qwen3vl_merger, 2048 values per token) and its first shard as the model
QWEN4_VISION = {"exe": "strata-vision", "mmproj": "/m/mmproj-BF16.gguf",
                "model": "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "gpu": False, "max_tokens": 300}


class Qwen4VisionSection(unittest.TestCase):
    def test_a_vision_section_starts_the_engine_with_pictures(self):
        a = engine_args(cfg(vision=QWEN4_VISION))
        self.assertIn("--vision", a)
        self.assertEqual(a.count("--vision"), 1)

    def test_no_section_no_pictures(self):
        self.assertNotIn("--vision", engine_args(cfg()))


if __name__ == "__main__":
    unittest.main()
