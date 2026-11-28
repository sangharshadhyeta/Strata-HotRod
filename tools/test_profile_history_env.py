"""The learned profile's history settings that setup writes into a Qwen3.8-Flash-Next config (setup.profile_history_env),
and the re-run rule that keeps the person's own values.

    python -m unittest tools.test_profile_history_env
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

KEYS = {"STRATA_PROFILE_HALFLIFE", "STRATA_PROFILE_SEED", "STRATA_PROFILE_RECORD"}


class ProfileHistory(unittest.TestCase):
    def test_the_qwen_families_get_the_settings(self):
        for family in ("qwen", "unsloth"):
            self.assertEqual(set(setup.profile_history_env(family)), KEYS, family)

    def test_another_family_gets_none(self):
        self.assertEqual(setup.profile_history_env("deepseek41"), {})

    def test_a_rerun_keeps_the_persons_values(self):
        old = {"env": {"STRATA_PROFILE_HALFLIFE": "0", "STRATA_PROFILE_SEED": "500"}}
        new = {"env": setup.profile_history_env("qwen"), "model_name": "m"}
        setup.carry_over(old, new)
        self.assertEqual((new["env"]["STRATA_PROFILE_HALFLIFE"], new["env"]["STRATA_PROFILE_SEED"]), ("0", "500"))

    def test_served_is_the_default_and_a_rerun_keeps_wanted(self):
        new = {"env": setup.profile_history_env("qwen"), "model_name": "m"}
        self.assertEqual(new["env"]["STRATA_PROFILE_RECORD"], "served")
        setup.carry_over({"env": {"STRATA_PROFILE_RECORD": "wanted"}}, new)
        self.assertEqual(new["env"]["STRATA_PROFILE_RECORD"], "wanted")

    def test_an_older_config_gets_the_new_settings(self):
        new = {"env": setup.profile_history_env("unsloth"), "model_name": "m-unsloth-q4"}
        setup.carry_over({"env": {"MY_VAR": "1"}}, new)
        self.assertEqual(new["env"], {**setup.PROFILE_HISTORY_SETTINGS, "MY_VAR": "1"})


if __name__ == "__main__":
    unittest.main()
