"""serve/test_donor_values.py - a donor row's value is the DONOR's: its saved row, else its solo profile's env, else the engine default.
Qwen's own environment (the host's "env") holding the same key with another value must never reach a donor row.

    python -m unittest serve.test_donor_values
"""
import unittest

from serve import runconfig as R

HOST_ENV = {"STRATA_ROUTE_RESIDENT_EDGE": "100", "STRATA_ROUTE_RESIDENT_RANKS": "0", "DS4_RING": "0", "DS4_LEND": "0"}
SOLO = {"args": ["--max-context", "65536"], "env": {"STRATA_ROUTE_RESIDENT_EDGE": "1", "STRATA_ROUTE_RESIDENT_RANKS": "3",
                                                   "DS4_RING": "32", "DS4_LEND": "1"}}


def cfg(seq_extra=None, host_env=HOST_ENV):
    seq = {"model": "DeepSeek-V4.1-Flash", "donor_url": "http://127.0.0.1:8102", "profile": "solo",
           "donor_profiles": {"solo": SOLO}}
    seq.update(seq_extra or {})
    return {"model": "Qwen3.8-Flash-Next", "env": dict(host_env), "sequential": seq}


class DonorRowsReadTheDonor(unittest.TestCase):
    def test_the_profile_value_is_shown_not_the_hosts(self):
        c = cfg()
        self.assertEqual(R._engine_value(c, "donor.STRATA_ROUTE_RESIDENT_EDGE"), 1.0)    # the donor's, not Qwen's 100
        self.assertEqual(R._engine_value(c, "donor.STRATA_ROUTE_RESIDENT_RANKS"), 3.0)   # not Qwen's 0
        self.assertEqual(R._engine_value(c, "donor.DS4_RING"), 32.0)                    # not Qwen's 0
        self.assertEqual(R._engine_value(c, "STRATA_ROUTE_RESIDENT_EDGE"), 100.0)       # the host's own row keeps the host's value

    def test_a_saved_donor_row_wins_over_the_profile(self):
        c = cfg({"donor_env": {"STRATA_ROUTE_RESIDENT_EDGE": "2"}})
        self.assertEqual(R._engine_value(c, "donor.STRATA_ROUTE_RESIDENT_EDGE"), 2.0)
        self.assertEqual(R._engine_value(c, "donor.DS4_RING"), 32.0)

    def test_no_profile_and_no_saved_row_is_the_default_not_the_host(self):
        c = cfg({"donor_profiles": {}})
        self.assertIsNone(R._engine_value(c, "donor.STRATA_ROUTE_RESIDENT_EDGE"))       # None: the engine's own default
        self.assertIsNone(R._engine_value(c, "donor.DS4_RING"))


if __name__ == "__main__":
    unittest.main()
