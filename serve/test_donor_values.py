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


class DonorContextView(unittest.TestCase):
    """The context gauge shows the donor's configured window while the donor has not reported one."""

    class Svc:
        def __init__(self, reported, rows, host_ctx):
            self.donor_ctx = reported
            self._rows = rows
            self.sequential = type("S", (), {"_host_context": lambda s: host_ctx})()

        def donor_settings_now(self):
            return self._rows

    def view(self, *a):
        from serve import server
        return server.Service.donor_ctx_view(self.Svc(*a)) if hasattr(server, "Service") else server.StrataService.donor_ctx_view(self.Svc(*a))

    def test_the_reported_window_wins(self):
        self.assertEqual(self.view({"tokens": 40, "max": 65536}, [], 262144)["max"], 65536)

    def test_a_saved_max_context_setting_is_shown_when_nothing_was_reported(self):
        v = self.view({}, [{"key": "max_context", "value": 131072}], 262144)
        self.assertEqual((v["tokens"], v["max"], v["configured"]), (0, 131072, True))

    def test_the_hosts_context_is_shown_without_a_saved_setting(self):
        v = self.view({}, [{"key": "max_context", "value": None}], 262144)
        self.assertEqual(v["max"], 262144)

    def test_nothing_configured_stays_empty(self):
        self.assertFalse(self.view({}, [], None).get("max"))
