"""serve/test_donor_env.py - the donor's launch environment is its own profile and the minimal extras, never the host's.

The host process (Qwen) is polluted here on purpose: its environment carries Qwen's settings (STRATA_ROUTE_RESIDENT_EDGE, DS4_RING,
EXE, CFG_EXTRA, EXTRA_ARGS, EXTRA_ENV).  DonorLaunch.start must pass the subprocess only KEEP_ENV, the launch block's own env, the
memory cap, the profile's arguments and the profile's env (plus the computed store).  Nothing is started: subprocess.run is replaced.

    python -m unittest serve.test_donor_env
"""
import os
import subprocess
import unittest
from unittest import mock

from serve import donor_start as DS

POLLUTED = {"STRATA_ROUTE_RESIDENT_EDGE": "100", "STRATA_ROUTE_RESIDENT_RANKS": "0", "DS4_RING": "0", "DS4_LEND": "0",
            "DS4_DENSE_RING": "5", "EXE": "/qwen/strata", "CFG_EXTRA": '{"x": 1}', "EXTRA_ARGS": "--reserve-mib 700",
            "EXTRA_ENV": "DS4_RING=0", "MEM_CAP_MIB": "1", "DS4_STORE_GB": "99"}
PROFILE_ENV = {"DS4_RING": "32", "DS4_LEND": "1", "STRATA_ROUTE_RESIDENT_RANKS": "3", "STRATA_ROUTE_RESIDENT_EDGE": "1",
               "STRATA_ROUTE_WMAX": "0.2"}
PROFILE_ARGS = ["--max-context", "65536", "--eos", "1"]


class DonorChildEnv(unittest.TestCase):
    def launch(self, env_patch):
        cfg = {"command": ["/bin/true"], "env": {"SROOT": "/donor", "CFG": "/donor/cfg.json"}, "info": "/tmp/unused-info.json",
               "log": "/tmp/unused-donor.log", "health_url": "http://127.0.0.1:9/health", "health_model": "deepseek-v4.1-flash",
               "port": 9}
        dl = DS.DonorLaunch(cfg)
        seen = {}

        def fake_run(command, env=None, **kw):           # the launcher is not run: its environment is what the test checks
            seen["env"] = dict(env)
            return subprocess.CompletedProcess(command, 1)

        with mock.patch.dict(os.environ, {**POLLUTED, **env_patch}, clear=False), \
                mock.patch.object(DS.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(dl, "running", return_value=False), mock.patch.object(dl, "health_ok", return_value=False), \
                mock.patch.object(dl, "stop", return_value=None):
            with self.assertRaises(DS.HandoffFailed):
                dl.start(PROFILE_ARGS, PROFILE_ENV, 10, 14000)
        return seen["env"]

    def test_the_child_gets_the_profile_and_the_minimal_extras_only(self):
        env = self.launch({"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": "/root"})
        for k in POLLUTED:
            if k in PROFILE_ENV or k in ("MEM_CAP_MIB", "EXTRA_ARGS", "EXTRA_ENV", "DS4_STORE_GB"):
                continue
            self.assertNotIn(k, env, f"the host's {k} reached the donor launcher")
        self.assertNotIn("EXE", env)
        self.assertNotIn("CFG_EXTRA", env)
        self.assertEqual(env["EXTRA_ARGS"], " ".join(PROFILE_ARGS))
        extra = dict(kv.split("=", 1) for kv in env["EXTRA_ENV"].split(","))
        self.assertEqual(extra, {**PROFILE_ENV, "DS4_STORE_GB": "10"})      # the profile's own values, nothing else
        self.assertEqual(env["MEM_CAP_MIB"], "14000")
        self.assertEqual(env["SROOT"], "/donor")                              # the launch block's own env

    def test_the_profile_value_wins_over_the_hosts_value_of_the_same_key(self):
        env = self.launch({})
        extra = dict(kv.split("=", 1) for kv in env["EXTRA_ENV"].split(","))
        self.assertEqual(extra["STRATA_ROUTE_RESIDENT_EDGE"], "1")          # the host's 100 never reaches the donor
        self.assertEqual(extra["DS4_RING"], "32")
        self.assertEqual(extra["STRATA_ROUTE_RESIDENT_RANKS"], "3")


if __name__ == "__main__":
    unittest.main()
