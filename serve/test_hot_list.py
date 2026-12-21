"""Unit tests of serve/hot_list.py: the reload budget comes from the engine's own start lines, and is written at unload."""
import json
import os
import tempfile
import unittest

from serve import hot_list as HL

START_LOG = (
    "strata generate: loaded 11.28 GiB at 0.53 GiB/s\n"
    "strata generate: expert cache 5552 slots, 5.95 GiB of VRAM; policy is\n"
    "strata serve: session is up (engine 0.1.45)\n"
)


class HotListTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.log = os.path.join(self.dir, "engine.log")
        self.args = ["--expert-profile", os.path.join(self.dir, "profile-empty.bin"),
                     "--expert-profile-save", os.path.join(self.dir, "profile-learned.bin"), "--max-context", "262144"]
        with open(self.log, "w") as f:
            f.write(START_LOG)

    def test_unload_writes_the_gpu_set_beside_the_profile(self):
        figs = HL.save_at_unload(self.args, self.log)
        self.assertEqual(figs["vram_slots"], 5552)
        self.assertEqual(figs["vram_gib"], 5.95)
        self.assertEqual(figs["ram_gib"], 11.28)
        self.assertEqual(figs["profile"], "profile-learned.bin")
        path = os.path.join(self.dir, HL.HOT_FILE)
        self.assertTrue(os.path.isfile(path))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "profile-learned.bin")))   # the profile is not written here

    def test_no_figures_keeps_the_earlier_file(self):
        HL.save_at_unload(self.args, self.log)
        with open(self.log, "w") as f:
            f.write("no start in this log\n")
        self.assertIsNone(HL.save_at_unload(self.args, self.log))
        with open(os.path.join(self.dir, HL.HOT_FILE)) as f:
            self.assertEqual(json.load(f)["vram_slots"], 5552)

    def test_start_uses_the_budget_rounded_up(self):
        HL.save_at_unload(self.args, self.log)
        out = HL.start_args({"fast_reload": True}, list(self.args))
        self.assertEqual(out[-2:], ["--resident-budget-gib", "5.95"])
        self.assertEqual(out[:len(self.args)], self.args)

    def test_switch_off_and_explicit_budgets_are_kept(self):
        HL.save_at_unload(self.args, self.log)
        self.assertEqual(HL.start_args({"fast_reload": False}, list(self.args)), self.args)
        self.assertEqual(HL.start_args({}, list(self.args)), self.args)      # off by default
        explicit = self.args + ["--mmap-experts"]
        self.assertEqual(HL.start_args({"fast_reload": True}, explicit), explicit)

    def test_no_file_no_change(self):
        self.assertEqual(HL.start_args({}, list(self.args)), self.args)
        self.assertIsNone(HL.save_at_unload([], self.log))


if __name__ == "__main__":
    unittest.main()
