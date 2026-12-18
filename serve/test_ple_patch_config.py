"""serve/test_ple_patch_config.py - the run config's "ple_patch" key becomes one engine "--ple-patch PATH" argument, and a
malformed value is refused before any engine starts.

    python -m unittest serve.test_ple_patch_config
"""
from __future__ import annotations

import unittest

from serve import runconfig


class PlePatchArgs(unittest.TestCase):
    def test_absent_or_empty_adds_nothing(self):
        self.assertEqual(runconfig.ple_patch_args({}), [])
        self.assertEqual(runconfig.ple_patch_args({"ple_patch": None}), [])
        self.assertEqual(runconfig.ple_patch_args({"ple_patch": ""}), [])

    def test_a_path_becomes_the_flag(self):
        self.assertEqual(runconfig.ple_patch_args({"ple_patch": "/mem/user.strplep"}), ["--ple-patch", "/mem/user.strplep"])

    def test_a_windows_path_stays_whole(self):
        self.assertEqual(runconfig.ple_patch_args({"ple_patch": "C:\\mem\\u.strplep"}), ["--ple-patch", "C:\\mem\\u.strplep"])

    def test_refused(self):
        for bad in (5, True, ["a"], {"path": "a"}, "   "):
            with self.assertRaises(ValueError, msg=repr(bad)):
                runconfig.ple_patch_args({"ple_patch": bad})


if __name__ == "__main__":
    unittest.main()
