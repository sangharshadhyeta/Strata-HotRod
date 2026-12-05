"""strata launch: the install tunes the engine for this PC by default, and --no-calibrate reaches setup (5 Dec). No engine, no download.

    python3 -m unittest tests.terminal.test_launch_calibrate
"""
from __future__ import annotations

import unittest

from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner
from tests.terminal.test_launch import HW_12, Home, catalog


class LaunchCalibrate(unittest.TestCase):
    def test_the_install_tunes_by_default(self):
        self.assertTrue(S.LaunchSettings().calibrate)
        with Home():
            cat = catalog(HW_12)
            s = S.LaunchSettings(family="qwen", model="IQ3_XXS", context=32768, vision="off")
            self.assertNotIn("--no-calibrate", Runner(s, catalog=cat).setup_args())

    def test_no_calibrate_reaches_setup(self):
        with Home():
            cat = catalog(HW_12)
            s = S.LaunchSettings(family="qwen", model="IQ3_XXS", context=32768, vision="off", calibrate=False)
            args = Runner(s, catalog=cat).setup_args()
            self.assertIn("--no-calibrate", args)
            self.assertEqual(args.count("--no-calibrate"), 1)


if __name__ == "__main__":
    unittest.main()
