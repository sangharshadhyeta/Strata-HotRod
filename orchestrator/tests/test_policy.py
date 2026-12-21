import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import policy  # noqa: E402

FP = json.load(open(os.path.join(os.path.dirname(HERE), "footprints.json"), encoding="utf-8"))
TOTAL = 31672


class PolicyTests(unittest.TestCase):
    def test_store_formula_matches_the_measured_evict_experiment(self):
        # evict_exp/exp.sh: STORE = (AV - 0.08 TOT - 7300 - 3700) / 1024 whole GB
        av = 27000
        expect = int((av - 0.08 * TOTAL - 7300 - 3700) // 1024)
        self.assertEqual(policy.donor_store_gb(av, TOTAL, FP), expect)
        self.assertEqual(policy.donor_cap_mib(av, TOTAL, FP), int(av - 0.08 * TOTAL))

    def test_store_refused_when_free_memory_is_too_small(self):
        self.assertIsNone(policy.donor_store_gb(8000, TOTAL, FP))

    def test_qwen_request_evicts_a_running_donor_only(self):
        d = policy.decide("qwen", False, True, 13, 27000, TOTAL, FP)
        self.assertEqual(d["action"], "evict_donor")
        d = policy.decide("qwen", True, False, None, 14000, TOTAL, FP)
        self.assertEqual(d["action"], "nothing")

    def test_handoff_order_evict_qwen_then_start_with_computed_store(self):
        d = policy.decide("auto", True, False, None, 14000, TOTAL, FP)
        self.assertEqual(d["action"], "evict_qwen")
        d = policy.decide("auto", False, False, None, 27000, TOTAL, FP)
        self.assertEqual(d["action"], "start_donor")
        self.assertEqual(d["store_gb"], policy.donor_store_gb(27000, TOTAL, FP))
        self.assertEqual(d["cap_mib"], policy.donor_cap_mib(27000, TOTAL, FP))

    def test_donor_running_with_store_is_kept(self):
        d = policy.decide("donor", False, True, 13, 20000, TOTAL, FP)
        self.assertEqual(d["action"], "nothing")
        d = policy.decide("donor", False, True, None, 20000, TOTAL, FP)
        self.assertEqual(d["action"], "evict_donor")

    def test_donor_up_beside_loaded_qwen_evicts_qwen(self):
        d = policy.decide("auto", True, True, 13, 14000, TOTAL, FP)
        self.assertEqual(d["action"], "evict_qwen")

    def test_refuse_when_no_room(self):
        d = policy.decide("donor", False, False, None, 8000, TOTAL, FP)
        self.assertEqual(d["action"], "refuse")

    def test_bad_want(self):
        with self.assertRaises(ValueError):
            policy.decide("both", False, False, None, 27000, TOTAL, FP)


if __name__ == "__main__":
    unittest.main()
