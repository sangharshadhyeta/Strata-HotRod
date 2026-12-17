"""serve/test_lora_config.py - the run config's "lora" key becomes repeated engine "--lora PATH:SCALE" arguments, and a
malformed entry is refused by name before any engine starts.

    python -m unittest serve.test_lora_config
"""
from __future__ import annotations

import math
import unittest

from serve import runconfig


class LoraArgs(unittest.TestCase):
    def test_absent_or_empty_adds_nothing(self):
        self.assertEqual(runconfig.lora_args({}), [])
        self.assertEqual(runconfig.lora_args({"lora": []}), [])

    def test_one_entry_with_scale(self):
        cfg = {"lora": [{"path": "/adapters/q4", "scale": 0.5}]}
        self.assertEqual(runconfig.lora_args(cfg), ["--lora", "/adapters/q4:0.5"])

    def test_default_scale_is_written_out(self):
        self.assertEqual(runconfig.lora_args({"lora": [{"path": "a.gguf"}]}), ["--lora", "a.gguf:1.0"])

    def test_repeated_and_windows_path(self):
        cfg = {"lora": [{"path": "C:\\adapters\\x.gguf", "scale": 2}, {"path": "/b/adapter_model.safetensors", "scale": 0}]}
        self.assertEqual(runconfig.lora_args(cfg), ["--lora", "C:\\adapters\\x.gguf:2.0", "--lora",
                                                    "/b/adapter_model.safetensors:0.0"])

    def test_refused_by_name(self):
        bad = [
            ({"lora": {"path": "a"}}, "must be a list"),
            ({"lora": ["a.gguf"]}, "entry 1 must be an object"),
            ({"lora": [{"scale": 1.0}]}, 'entry 1 needs a "path"'),
            ({"lora": [{"path": "  "}]}, 'entry 1 needs a "path"'),
            ({"lora": [{"path": "a", "scale": True}]}, '"scale" must be a finite number'),
            ({"lora": [{"path": "a", "scale": -0.1}]}, '"scale" must be a finite number'),
            ({"lora": [{"path": "a", "scale": math.nan}]}, '"scale" must be a finite number'),
            ({"lora": [{"path": "a", "scale": "1"}]}, '"scale" must be a finite number'),
            ({"lora": [{"path": "a"}, {"path": "b", "rank": 8}]}, "entry 2 has keys this engine does not read: rank"),
        ]
        for cfg, needle in bad:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError) as ctx:
                    runconfig.lora_args(cfg)
                self.assertIn(needle, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
