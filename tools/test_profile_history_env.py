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
TOP10 = {"layers": 48, "experts": 512, "top_k": 10, "total_experts": 48 * 512}


class ProfileHistory(unittest.TestCase):
    def test_every_moe_shape_gets_the_settings(self):
        self.assertTrue(KEYS <= set(setup.shared_serving_env(TOP10)))
        self.assertTrue(KEYS <= set(setup.shared_serving_env({"layers": 40, "experts": 256, "top_k": 8})))

    def test_a_model_without_the_shape_still_gets_the_history(self):
        self.assertTrue(KEYS <= set(setup.shared_serving_env({})))

    def test_an_intel_card_is_left_as_upstream_writes_it(self):
        self.assertEqual(setup.shared_serving_env(TOP10, intel=True), {})

    def test_a_rerun_keeps_the_persons_values(self):
        old = {"env": {"STRATA_PROFILE_HALFLIFE": "0", "STRATA_PROFILE_SEED": "500"}}
        new = {"env": setup.shared_serving_env(TOP10), "model_name": "m"}
        setup.carry_over(old, new)
        self.assertEqual((new["env"]["STRATA_PROFILE_HALFLIFE"], new["env"]["STRATA_PROFILE_SEED"]), ("0", "500"))

    def test_served_is_the_default_and_a_rerun_keeps_wanted(self):
        new = {"env": setup.shared_serving_env(TOP10), "model_name": "m"}
        self.assertEqual(new["env"]["STRATA_PROFILE_RECORD"], "served")
        setup.carry_over({"env": {"STRATA_PROFILE_RECORD": "wanted"}}, new)
        self.assertEqual(new["env"]["STRATA_PROFILE_RECORD"], "wanted")


class RankWindow(unittest.TestCase):
    def test_the_window_comes_from_the_top_k(self):
        self.assertEqual(setup.shared_serving_env(TOP10)["STRATA_ROUTE_RESIDENT_RANKS"], "3-9")
        self.assertEqual(setup.shared_serving_env({"top_k": 8})["STRATA_ROUTE_RESIDENT_RANKS"], "3-7")

    def test_no_window_without_a_top_k_of_four_or_more(self):
        self.assertNotIn("STRATA_ROUTE_RESIDENT_RANKS", setup.shared_serving_env({"top_k": 3}))


if __name__ == "__main__":
    unittest.main()
