"""serve/test_suffix_history_config.py - the run config's "suffix_history" keys become the engine's --suffix-history arguments.

    python -m unittest serve.test_suffix_history_config
"""
from __future__ import annotations

import unittest

from serve import runconfig


class SuffixHistoryArgs(unittest.TestCase):
    def test_absent_or_empty_adds_nothing(self):
        self.assertEqual(runconfig.suffix_history_args({}), [])
        self.assertEqual(runconfig.suffix_history_args({"suffix_history": None}), [])
        self.assertEqual(runconfig.suffix_history_args({"suffix_history": ""}), [])

    def test_a_path(self):
        self.assertEqual(runconfig.suffix_history_args({"suffix_history": "/h/s.bin"}), ["--suffix-history", "/h/s.bin"])

    def test_with_a_size(self):
        cfg = {"suffix_history": "/h/s.bin", "suffix_history_tokens": 500000}
        self.assertEqual(runconfig.suffix_history_args(cfg), ["--suffix-history", "/h/s.bin", "--suffix-history-tokens", "500000"])

    def test_refused(self):
        for bad in ({"suffix_history": 5}, {"suffix_history": ["a"]}, {"suffix_history": "  "},
                    {"suffix_history": "a", "suffix_history_tokens": 10}, {"suffix_history": "a", "suffix_history_tokens": True},
                    {"suffix_history": "a", "suffix_history_tokens": "9999"}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                runconfig.suffix_history_args(bad)


if __name__ == "__main__":
    unittest.main()
