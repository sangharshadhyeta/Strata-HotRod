"""The desktop calibration for a DeepSeek profile (5 Dec): measured by tools/calibrate_ds.py without writing the config; the review
shows the env values and leaves the args alone; a refusal is said. No engine, no GPU: calibrate_ds.run is patched.

    python3 -I -m unittest tests.terminal.test_calibration_ds
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from strata_control import calibration, profiles  # noqa: E402
from strata_control.profiles import ProfileError  # noqa: E402
import calibrate_ds  # noqa: E402


class DeepSeekDesktopCalibration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patcher = mock.patch.dict(os.environ, {"STRATA_PROFILE_DIR": str(self.root / "profiles"),
                                           "STRATA_RUNTIME_DIR": str(self.root / "runtime"),
                                           "XDG_CONFIG_HOME": str(self.root / "settings"),
                                           "APPDATA": str(self.root / "settings"),
                                           "STRATA_API_KEY": ""})
        patcher.start()
        self.addCleanup(patcher.stop)
        engine = self.root / "strata-dsv41"
        engine.write_bytes(b"fake engine")
        engine.chmod(0o700)
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json"):
            (tokenizer / name).write_text("{}", encoding="utf-8")
        pack = self.root / "pack"
        pack.mkdir()
        (pack / "ds4.txt").write_text("arch deepseek41\n", encoding="utf-8")
        self.config = self.root / "strata-ds41v.json"
        self.config.write_text(json.dumps({"exe": str(engine), "tokenizer": str(tokenizer), "arch": "deepseek41",
                                           "args": ["--pack", str(pack), "--max-context", "65536"],
                                           "cwd": str(self.root), "model_name": "deepseek-v4.1-flash", "port": 8096,
                                           "env": {}}), encoding="utf-8")
        profiles.create("ds", str(self.config))
        for target, value in (("_hardware_key", "test-gpu|24GB|test-cpu"), ("_port_active", False)):
            p = mock.patch(f"strata_control.calibration.{target}", return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.output = self.root / "report.json"

    def fake_run(self, cfg_path, *, say=print, key=None, write=True, **_):
        self.assertFalse(write, "the desktop measure must not write the config")
        return {"settings": {}, "env": {"DS4_READERS": "16"}, "tuned": {"ds4_readers": {"value": 16, "key": key}},
                "report": {"default": 12, "verdicts": {}, "legs": {}, "trained": {"rounds": 2}}}

    def test_env_values_are_validated(self):
        self.assertEqual(calibration._validate_env({"DS4_READERS": "16", "DS4_IO_CPUS": "free"}),
                         {"DS4_READERS": "16", "DS4_IO_CPUS": "free"})
        for bad in ({"DS4_READERS": "0"}, {"DS4_READERS": "99"}, {"DS4_READERS": "x"}, {"DS4_IO_CPUS": "on"},
                    {"DS4_MASK": "0.5"}, "not a dict"):
            with self.assertRaises(ProfileError, msg=str(bad)):
                calibration._validate_env(bad)

    def test_measure_keeps_the_values_out_of_the_config_and_reviews_them(self):
        before = self.config.read_text(encoding="utf-8")
        with mock.patch("tools.calibrate_ds.run", side_effect=self.fake_run):
            report = calibration.measure("ds", self.output, exclusive_ack=True, say=lambda _m: None)
        self.assertEqual(self.config.read_text(encoding="utf-8"), before)     # nothing written by the measurement
        self.assertEqual(report["env"], {"DS4_READERS": "16"})
        self.assertEqual(report["settings"], {})
        self.assertEqual(report["tuned"]["ds4_readers"]["value"], 16)
        review = calibration.review("ds", self.output)
        self.assertEqual(review["env"], {"DS4_READERS": "16"})
        self.assertEqual(review["after_env"], {"DS4_READERS": "16"})
        self.assertEqual(review["after_args"], review["before_args"])        # no Qwen flag defaults added to a DeepSeek config
        self.assertNotIn("--spec-min-p", review["after_args"])

    def test_a_refusal_is_said_and_changes_nothing(self):
        refused = {"refused": "not calibrated: a server is running on port 8096.", "settings": {}}
        with mock.patch("tools.calibrate_ds.run", return_value=refused):
            with self.assertRaises(ProfileError) as ctx:
                calibration.measure("ds", self.output, exclusive_ack=True, say=lambda _m: None)
        self.assertIn("server is running", str(ctx.exception))
        self.assertFalse(self.output.exists())

    def test_a_hand_set_env_value_is_kept_in_the_preview(self):
        cfg = json.loads(self.config.read_text(encoding="utf-8"))
        cfg["env"] = {"DS4_IO_CPUS": "free"}
        self.config.write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch("tools.calibrate_ds.run", side_effect=self.fake_run):
            calibration.measure("ds", self.output, exclusive_ack=True, say=lambda _m: None)
        review = calibration.review("ds", self.output)
        self.assertEqual(review["after_env"], {"DS4_IO_CPUS": "free", "DS4_READERS": "16"})


if __name__ == "__main__":
    unittest.main()
