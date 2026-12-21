"""serve/test_donor_settings.py - the DeepSeek section's Model settings: validated, written to the run config (the earlier file kept),
read back by /metrics, and put into the donor's arguments and its own config file at its next start.  Served by the real serve() on
port 8165 with a MockEngine; the donor is never started (the launcher's run is replaced).

    python -m unittest serve.test_donor_settings
"""
import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import donor_settings as DSET
from serve import donor_start as DS
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

PORT = 8165
ROOT = Path(__file__).resolve().parents[1]


def run_config(tmp: Path, seq_extra=None) -> Path:
    cfg = {"model": "Qwen3.8-Flash-Next", "sequential": {"model": "DeepSeek-V4.1-Flash", "donor_url": "http://127.0.0.1:9",
                                                         "profile": "solo", "donor_profiles": {"solo": {"args": ["--max-context", "65536", "--eos", "1"], "env": {"DS4_RING": "32"}}},
                                                         "step": {"cap": 300, "win": 8}, "donor_sampling": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05},
                                                         "donor_slot_dir": str(tmp), "host_slot_dir": str(tmp), "map_cmd": "/bin/true"}}
    cfg["sequential"].update(seq_extra or {})
    p = tmp / "run.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


class Checks(unittest.TestCase):
    def test_unknown_and_out_of_range_values_are_refused(self):
        with self.assertRaises(ValueError):
            DSET.check({"not_a_setting": 1})
        with self.assertRaises(ValueError):
            DSET.check({"sampling.top_p": 1.5})                   # above 1
        with self.assertRaises(ValueError):
            DSET.check({"sampling.top_k": 0})                     # below 1
        with self.assertRaises(ValueError):
            DSET.check({"anthropic_thinking": "maybe"})           # not a choice
        with self.assertRaises(ValueError):
            DSET.check({"fit_max_tokens": "yes"})                 # not a bool
        with self.assertRaises(ValueError):
            DSET.check({"max_context": 2.5})                      # a whole number
        self.assertEqual(DSET.check({"sampling.top_k": 40, "mtp": False, "step.cap": None}),
                         {"sampling.top_k": 40, "mtp": False, "step.cap": None})

    def test_the_whitelist_is_the_donors_own_table_plus_the_hand_off_knobs(self):
        names = {n for n, *_ in DSET.DONOR_CONFIG}
        self.assertEqual(len(names), 15)                          # DeepSeek's EDITABLE rows that are config keys
        self.assertIn("sampling.temperature", names)
        self.assertIn("vram_reserve_mib", {n for n, *_ in DSET.DONOR_ARGS})


class HostWrite(unittest.TestCase):
    def test_a_value_goes_into_the_donor_block_and_null_takes_it_out(self):
        cfg = {"sequential": {"model": "x"}}
        new, changed = DSET.apply_host(cfg, {"mtp": False, "sampling.top_k": 20})
        self.assertEqual(new["sequential"]["donor_settings"], {"mtp": False, "sampling.top_k": 20})
        self.assertEqual(changed, ["mtp", "sampling.top_k"])
        self.assertNotIn("donor_settings", cfg["sequential"])     # the input is not changed
        back, changed = DSET.apply_host(new, {"mtp": None, "sampling.top_k": None})
        self.assertNotIn("donor_settings", back["sequential"])    # empty object goes
        self.assertEqual(changed, ["mtp", "sampling.top_k"])

    def test_the_hand_off_knobs_write_where_the_step_reads_them(self):
        new, _ = DSET.apply_host({"sequential": {}}, {"donor_sampling.temperature": 0.7, "step.cap": 500})
        self.assertEqual(new["sequential"]["donor_sampling"], {"temperature": 0.7})
        self.assertEqual(new["sequential"]["step"], {"cap": 500})

    def test_no_sequential_object_is_refused(self):
        with self.assertRaises(ValueError):
            DSET.apply_host({"model": "q"}, {"mtp": True})


class StartArgs(unittest.TestCase):
    def test_arguments_follow_the_saved_values(self):
        base = ["--max-context", "65536", "--eos", "1"]
        self.assertEqual(DSET.donor_args(base, {"max_context": 131072}), ["--max-context", "131072", "--eos", "1"])
        self.assertEqual(DSET.donor_args(base, {"no_expert_cache": True}), base + ["--no-expert-cache"])
        self.assertEqual(DSET.donor_args(base + ["--no-expert-cache"], {"no_expert_cache": False}), base)
        self.assertEqual(DSET.donor_args(base, {"vram_reserve_mib": 700}), base + ["--vram-reserve-mib", "700"])
        self.assertEqual(DSET.donor_args(base, None), base)

    def test_the_donors_config_file_gets_its_keys_nested_and_keeps_a_backup(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "donor.json"
            p.write_text(json.dumps({"sampling": {"temperature": 1.0, "top_p": 0.95}, "mtp": True, "name": "x"}))
            self.assertTrue(DSET.write_donor_config(str(p), {"sampling.temperature": 0.6, "mtp": None, "lazy_load": True}))
            got = json.loads(p.read_text())
            self.assertEqual(got["sampling"], {"temperature": 0.6, "top_p": 0.95})   # the other key stays
            self.assertNotIn("mtp", got)
            self.assertTrue(got["lazy_load"])
            self.assertTrue((Path(d) / "donor.json.bak").exists())
            self.assertFalse(DSET.write_donor_config(str(p), {}))                  # nothing to put in: no write

    def test_a_start_puts_the_saved_values_into_its_arguments_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            donor_cfg = Path(d) / "solo_cfg.json"
            donor_cfg.write_text(json.dumps({"name": "ds"}))
            dl = DS.DonorLaunch({"command": ["/bin/true"], "env": {"CFG": str(donor_cfg)}, "info": str(Path(d) / "i.json"),
                                 "log": str(Path(d) / "l.log"), "health_url": "http://127.0.0.1:9/health",
                                 "health_model": "deepseek-v4.1-flash", "port": 9})
            seen = {}

            def fake_run(command, env=None, **kw):
                seen["env"] = dict(env)
                return subprocess.CompletedProcess(command, 1)
            with mock.patch.object(DS.subprocess, "run", side_effect=fake_run), mock.patch.object(dl, "running", return_value=False), \
                    mock.patch.object(dl, "health_ok", return_value=False), mock.patch.object(dl, "stop", return_value=None):
                with self.assertRaises(DS.HandoffFailed):
                    dl.start(["--max-context", "65536"], {"DS4_RING": "32"}, 10, 14000,
                             settings={"max_context": 131072, "sampling.top_k": 20, "no_expert_cache": True})
            self.assertEqual(seen["env"]["EXTRA_ARGS"], "--max-context 131072 --no-expert-cache")
            self.assertEqual(json.loads(donor_cfg.read_text())["sampling"], {"top_k": 20})


class RouteAndView(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg_path = run_config(self.tmp)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello."), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.donor_model = "DeepSeek-V4.1-Flash"
        self.svc.config_path = str(self.cfg_path)
        self.httpd = serve(self.svc, port=PORT)
        self.base = f"http://127.0.0.1:{PORT}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        req = urllib.request.Request(self.base + "/donor/settings", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.load(r)

    def row(self, m, key):
        return next(r for r in m["engine"]["donor"]["settings"] if r["key"] == key)

    def test_set_persists_shows_after_reload_and_default_restores(self):
        self.assertIsNone(self.row(self.metrics(), "mtp")["value"])           # the donor's default
        r = self.post({"set": {"mtp": False, "sampling.top_k": 20, "step.cap": 500}})
        self.assertEqual(sorted(r["changed"]), ["mtp", "sampling.top_k", "step.cap"])
        saved = json.loads(self.cfg_path.read_text())
        self.assertEqual(saved["sequential"]["donor_settings"], {"mtp": False, "sampling.top_k": 20})
        self.assertEqual(saved["sequential"]["step"]["cap"], 500)
        self.assertTrue(self.cfg_path.with_name("run.json.bak").exists())
        m = self.metrics()                                                    # a fresh read: the page after a reload
        self.assertIs(self.row(m, "mtp")["value"], False)
        self.assertEqual(self.row(m, "sampling.top_k")["value"], 20)
        self.assertEqual(self.row(m, "step.cap")["value"], 500)
        self.post({"set": {"mtp": None, "sampling.top_k": None}})             # default restores
        m = self.metrics()
        self.assertIsNone(self.row(m, "mtp")["value"])
        self.assertIsNone(self.row(m, "sampling.top_k")["value"])

    def test_a_bad_value_is_refused_and_the_file_is_not_touched(self):
        before = self.cfg_path.read_text()
        req = urllib.request.Request(self.base + "/donor/settings", data=json.dumps({"set": {"sampling.top_p": 9}}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 400)
        self.assertEqual(self.cfg_path.read_text(), before)

    def test_the_settings_rows_come_with_the_profile_launch_state(self):
        m = self.metrics()
        self.assertTrue(any(r["key"] == "vram_reserve_mib" and r["where"] == "args" for r in m["engine"]["donor"]["settings"]))


if __name__ == "__main__":
    unittest.main()
