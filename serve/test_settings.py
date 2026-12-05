"""The About page's engine switches and the Reload button.

Only the keys the switches list can be written (the allow-list); a request with one bad value changes nothing; a switch on
"default" leaves the config and the engine's command line as they were; POST /reload is refused while a request runs
or waits, rebuilds the engine's arguments from the saved file (the way the server does at its start), and a file or an
engine that does not start leaves the earlier settings in place with the server up.  The reload tests run the real
StrataEngine and Service over HTTP with the fake engine of test_parallel.

    python -m unittest serve.test_settings -v
"""
import copy
import json
import subprocess
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import engine_switches, ds_pictures, runconfig, test_parallel
from serve.server import engine_args, engine_spawn_from_config

REAL_POPEN = subprocess.Popen
SWITCH_KEYS = sorted(runconfig.SWITCHES)
DEFAULTS = {k: None for k in SWITCH_KEYS}
DS = {"arch": "deepseek41", "exe": "fake-strata", "args": ["--pack", "/p", "--max-context", "4096"]}


class Allowlist(unittest.TestCase):
    def test_only_the_listed_keys_can_be_written(self):
        cfg = {"args": ["--pack", "/p"], "arch": "deepseek41"}
        for key in ("exe", "api_key", "host", "cors_origins", "trusted_origins", "allowed_hosts", "mcp", "before_load",
                    "args", "env", "cwd", "user_args", "--vision", "sampling", "sampling.foo", "vision"):
            before = copy.deepcopy(cfg)
            with self.assertRaises(ValueError, msg=key):
                runconfig.apply(cfg, {key: "x"})
            self.assertEqual(cfg, before, key)

    def test_the_switches_are_the_only_new_keys_and_each_has_a_restart_rule(self):
        self.assertEqual([k for k in SWITCH_KEYS if "write" not in runconfig.SWITCHES[k]], ["client_dead_s", "client_timeout_s", "drafting", "dspark", "kv_grow", "parallel", "pictures"])
        for key, spec in runconfig.SWITCHES.items():
            self.assertIn(spec["restart"], ("reload", "full"), key)
            self.assertIn(spec["kind"], ("toggle", "words", "count", "number", "text"), key)
            self.assertIn("default", spec, key)
            self.assertTrue(spec["help"].endswith("."), key)
        self.assertEqual(runconfig.SWITCHES["pictures"]["restart"], "full")       # read when the server starts (svc.vision)
        self.assertEqual(runconfig.SWITCHES["dspark"]["flag"], "--dspark")
        self.assertEqual(runconfig.SWITCHES["pictures"]["flag"], "--vision")
        # a pure on/off is a toggle (one push key on the page); a choice of three or more is a rotary
        self.assertEqual({k for k, s in runconfig.SWITCHES.items() if s["kind"] == "toggle" and "write" not in s}, {"kv_grow", "pictures"})
        self.assertEqual(runconfig.SWITCHES["dspark"]["kind"], "words")           # auto, on, off
        self.assertEqual(runconfig.options_of("kv_grow"), [(True, "On"), (False, "Off")])   # the on word comes first


class Values(unittest.TestCase):
    def test_bad_values_change_nothing(self):
        cfg = {**DS, "parallel": 2}
        before = copy.deepcopy(cfg)
        bad = ({"kv_grow": True, "parallel": 0}, {"parallel": 2.5}, {"parallel": -1}, {"kv_grow": 1}, {"kv_grow": "on"},
               {"parallel": "2"}, {"parallel": True}, {"drafting": "auto"}, {"drafting": "MTP"}, {"drafting": "mtp"},
               {"dspark": "none"}, {"dspark": "auto"}, {"pictures": "yes"}, {"pictures": True},
               {"client_dead_s": False}, {"client_dead_s": -1}, {"client_dead_s": "60"}, {"client_timeout_s": 0},
               {"client_timeout_s": -5}, {"client_timeout_s": "120"}, {"kv_grow": True, "exe": "/bin/sh"})
        for changes in bad:
            with self.assertRaises(ValueError, msg=changes):
                runconfig.apply(cfg, changes)
            self.assertEqual(cfg, before, changes)            # one bad value: none of the others is written either

    def test_the_listed_values_are_written(self):
        new, changed = runconfig.apply(dict(DS), {"kv_grow": False, "parallel": 2, "dspark": "off",
                                                  "client_dead_s": 0, "client_timeout_s": 300.5})
        self.assertEqual(sorted(changed), ["client_dead_s", "client_timeout_s", "dspark", "kv_grow", "parallel"])
        self.assertIs(new["kv_grow"], False)
        self.assertEqual(new["parallel"], 2)
        self.assertEqual(new["client_dead_s"], 0.0)
        self.assertEqual(new["client_timeout_s"], 300.5)
        self.assertEqual(new["args"][-2:], ["--dspark", "off"])     # the engine's own flag, as setup writes it
        qwen, changed = runconfig.apply({"arch": "qwen4exp", "args": []}, {"drafting": "dflash2", "parallel": 8})
        self.assertEqual(sorted(changed), ["drafting", "parallel"])
        self.assertEqual((qwen["drafting"], qwen["parallel"]), ("dflash2", 8))

    def test_the_batch_offers_what_each_engine_runs(self):
        # DeepSeek: 2 at most (src/dsv41/ds4_batch.hpp kSlots); the others: serve/server.py PARALLEL_MAX
        ds = {s["key"]: s for s in runconfig.view(dict(DS), "x.json")["switches"]}
        self.assertEqual((ds["parallel"]["kind"], ds["parallel"]["options"]), ("number", []))
        qwen = {s["key"]: s for s in runconfig.view({"arch": "qwen4exp", "args": []}, "x.json")["switches"]}
        self.assertEqual([v for v, _ in qwen["parallel"]["options"]], list(range(2, runconfig.PARALLEL_MAX + 1)))
        saved = {s["key"]: s for s in runconfig.view({"arch": "qwen4exp", "args": [], "parallel": 4}, "x.json")["switches"]}
        self.assertEqual(saved["parallel"]["value"], 4)           # lit: the saved value
        self.assertIsNone(qwen["parallel"]["value"])               # nothing saved: Default

    def test_a_free_number_takes_the_same_rule_as_the_server(self):
        from serve.server import client_dead_s, client_timeout_s
        for key, reader, good, bad in (("client_dead_s", client_dead_s, (0, 0.5, 300), (-1, True, "60")),
                                       ("client_timeout_s", client_timeout_s, (0.5, 120, 300), (0, -5, "120"))):
            for v in good:
                new, _ = runconfig.apply({key: 1}, {key: v})
                self.assertEqual(reader(new), float(v), (key, v))
            for v in bad:
                with self.assertRaises(ValueError, msg=(key, v)):
                    runconfig.apply({key: 1}, {key: v})
                with self.assertRaises(ValueError, msg=(key, v)):
                    reader({key: v})                       # the server refuses the same values in the file
        view = {s["key"]: s for s in runconfig.view(dict(DS, client_timeout_s=90), "x.json")["switches"]}
        self.assertEqual(view["client_timeout_s"]["value"], 90)
        self.assertEqual(view["client_timeout_s"]["default_value"], 60.0)
        self.assertFalse(view["client_timeout_s"]["off"])
        self.assertTrue(view["client_dead_s"]["off"])
        self.assertIn("Default: 60 s.", view["client_timeout_s"]["help"])     # the default is read from the constant

    def test_the_drafter_of_each_engine_is_its_own(self):
        self.assertNotIn("drafting", [s["key"] for s in runconfig.view(dict(DS), "x.json")["switches"]])
        self.assertIn("dspark", [s["key"] for s in runconfig.view(dict(DS), "x.json")["switches"]])
        with self.assertRaises(ValueError):
            runconfig.apply(dict(DS), {"drafting": "mtp"})
        with self.assertRaises(ValueError):
            runconfig.apply({"arch": "qwen4exp", "args": []}, {"dspark": "on"})

    def test_a_setup_word_lights_the_default_key(self):
        cfg = {**DS, "args": ["--pack", "/p", "--dspark", "auto", "--vision", "on"]}
        switches = {s["key"]: s for s in runconfig.view(cfg, "x.json")["switches"]}
        self.assertIsNone(switches["dspark"]["value"])             # "auto" is the engine's default
        self.assertEqual(switches["pictures"]["value"], "on")      # "on" is an option, so it is lit
        self.assertIn("Default: auto.", switches["dspark"]["help"])

    def test_the_page_gets_each_default_and_its_words(self):
        # the page flips a toggle and saves the default as null: it needs the raw default and the on word first
        ds = {s["key"]: s for s in runconfig.view(dict(DS), "x.json")["switches"]}
        self.assertIs(ds["kv_grow"]["default"], True)
        self.assertEqual(ds["kv_grow"]["options"][0][0], True)
        self.assertEqual(ds["pictures"]["default"], "on")
        self.assertEqual(ds["pictures"]["default_text"], "on")
        self.assertEqual(ds["parallel"]["default"], 1)
        self.assertEqual(ds["dspark"]["default_text"], "auto")
        self.assertEqual(ds["client_timeout_s"]["default"], 60.0)
        off = {s["key"]: s for s in runconfig.view(dict(DS, kv_grow=False, args=DS["args"] + ["--vision", "off"]), "x.json")["switches"]}
        self.assertIs(off["kv_grow"]["value"], False)              # saved: the page shows OFF
        self.assertEqual(off["pictures"]["value"], "off")
        # the engine's own default is saved as null by the page; the server takes the key out
        new, changed = runconfig.apply(dict(DS, kv_grow=False), {"kv_grow": None})
        self.assertEqual(changed, ["kv_grow"])
        self.assertNotIn("kv_grow", new)

    def test_the_picture_switch_is_the_vision_word_in_args(self):
        new, changed = runconfig.apply(dict(DS), {"pictures": "off"})
        self.assertEqual(changed, ["pictures"])
        self.assertEqual(new["args"][-2:], ["--vision", "off"])
        self.assertEqual(new["user_args"], ["--vision", "off"])          # a value the person set survives setup
        self.assertFalse(ds_pictures.vision_wanted(new["args"]))
        back, _ = runconfig.apply(new, {"pictures": None})
        self.assertNotIn("--vision", back["args"])
        self.assertTrue(ds_pictures.vision_wanted(back["args"]))

    def test_arch_only_switches_are_refused_for_another_engine(self):
        qwen = {"args": ["--pack", "/p"], "arch": "qwen4exp"}
        view = runconfig.view(qwen, "strata-q.json")
        self.assertEqual(sorted(s["key"] for s in view["switches"]),
                         ["client_dead_s", "client_timeout_s", "drafting", "parallel"])
        for key in ("kv_grow", "pictures"):
            with self.assertRaises(ValueError, msg=key):
                runconfig.apply(qwen, {key: runconfig.options_of(key, qwen)[0][0]})
        self.assertIn("kv_grow", [s["key"] for s in runconfig.view(DS, "strata-d.json")["switches"]])

    def test_view_says_what_reload_applies(self):
        view = runconfig.view(dict(DS, mtp=False, idle_unload_s=30), "strata-d.json")
        restart = {k["key"]: k["restart"] for k in view["keys"]}
        self.assertEqual(restart["mtp"], "reload")
        self.assertEqual(restart["idle_unload_s"], "full")        # the server reads it at its start
        switches = {s["key"]: s for s in view["switches"]}
        self.assertEqual(switches["pictures"]["restart"], "full")
        self.assertEqual(switches["parallel"]["restart"], "reload")
        self.assertEqual(switches["parallel"]["kind"], "number")                  # DeepSeek: any number that fits
        self.assertEqual(switches["parallel"]["kind"], "number")
        self.assertEqual(switches["client_dead_s"]["kind"], "number")


class Defaults(unittest.TestCase):
    def test_default_leaves_the_config_and_the_command_line_as_they_were(self):
        base = copy.deepcopy(DS)                                      # nothing set: no switch key, no --vision
        before_args = engine_args(copy.deepcopy(base))
        quiet = {k: v for k, v in DEFAULTS.items() if k not in base.get("args", [])}   # --max-context is already set
        new, changed = runconfig.apply(base, quiet)                   # every switch on default
        self.assertEqual(changed, [])
        self.assertEqual(new, base)
        self.assertEqual(engine_args(new), before_args)
        self.assertNotIn("env", new)

    def test_default_takes_setups_explicit_picture_flag_out_and_the_engine_default_is_on(self):
        # setup writes "--vision on"; the default removes it (the engine's own default, vision = true, is the same)
        base = {**DS, "args": ["--pack", "/p", "--max-context", "4096", "--vision", "on"]}
        new, changed = runconfig.apply(base, {"pictures": None})
        self.assertEqual(changed, ["pictures"])
        self.assertEqual(new["args"], ["--pack", "/p", "--max-context", "4096"])

    def test_switch_values_reach_the_command_line(self):
        on, _ = runconfig.apply(dict(DS), {"kv_grow": True, "parallel": 2})
        args = engine_args(on)
        self.assertIn("--kv-grow", args)
        self.assertEqual(args[args.index("--batch") + 1], "2")
        off, _ = runconfig.apply(dict(DS), {"kv_grow": False})
        self.assertIn("--no-kv-grow", engine_args(off))
        self.assertNotIn("--kv-grow", engine_args(dict(DS)))          # default: the engine's own elastic K/V (no flag)
        self.assertNotIn("--batch", engine_args(dict(DS)))            # default: one request at a time


class Reload(test_parallel.FakeEngineCase):
    """The real StrataEngine and Service, the fake engine behind them, and POST /reload over HTTP."""

    def setUp(self):
        import serve.server as server
        self.start(4)
        script = Path(self.tmp.name) / "fake_strata.py"
        real = REAL_POPEN                       # restarts launch the fake engine too (the start above patched it only briefly)
        patch = mock.patch.object(server.subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.cfg = Path(self.tmp.name) / "strata-test.json"
        self.write({"exe": "fake-strata", "args": ["--max-context", "4096"], "parallel": 2})
        self.svc.config_path = str(self.cfg)
        self.svc.reload_overrides = {"offline": False, "parallel": None, "batch_groups": None, "batch_telemetry": None,
                                     "multi": False, "gpu": None}

    def write(self, obj, text=None):
        self.cfg.write_text(text if text is not None else json.dumps(obj), encoding="utf-8")

    def post(self, path="/reload", body=b"{}", headers=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.base + path, data=body, headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode() or "{}")

    def test_reload_rebuilds_the_arguments_from_the_saved_file(self):
        self.assertEqual(self.engine.batch, 4)
        code, body = self.post()
        self.assertEqual((code, body), (200, {"status": "reloaded"}))
        self.assertEqual(self.engine.spawn[1][self.engine.spawn[1].index("--batch") + 1], "2")
        self.assertEqual(self.engine.batch, 2)                        # the restarted engine runs with the file's value
        self.assertEqual(self.svc.requested_slots, 2)
        self.assertEqual(self.chat("after the reload")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_file_edited_with_a_switch_is_used_by_the_next_reload(self):
        self.write({"exe": "fake-strata", "args": ["--max-context", "4096"], "parallel": 4})
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(self.engine.batch, 4)

    def test_the_command_line_overrides_count_again(self):
        self.svc.reload_overrides["parallel"] = 3                    # --parallel 3 at the start
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(self.engine.spawn[1][self.engine.spawn[1].index("--batch") + 1], "3")

    def test_a_change_saved_during_the_reload_still_asks_for_one(self):
        import serve.server as server
        real_restart = self.engine.restart

        def restart_while_the_file_changes():
            self.write({"exe": "fake-strata", "args": ["--max-context", "4096"], "parallel": 4})
            real_restart()
        with mock.patch.object(self.engine, "restart", restart_while_the_file_changes):
            self.assertEqual(self.post()[0], 200)
        self.assertNotEqual(self.svc.reload_applied, server.reload_state_of(self.cfg))

    def test_busy_is_refused_with_409_and_nothing_changes(self):
        before = self.engine.spawn
        self.assertTrue(self.svc.fifo.acquire(timeout=5))            # a request holds the engine
        try:
            code, body = self.post()
        finally:
            self.svc.fifo.release()
        self.assertEqual(code, 409, body)
        self.assertIs(self.engine.spawn, before)
        self.assertEqual(self.engine.batch, 4)

    def test_a_bad_file_is_refused_with_400_and_nothing_changes(self):
        before = self.engine.spawn
        self.write(None, text='{"exe": "fake-strata", "args": [')
        code, body = self.post()
        self.assertEqual(code, 400, body)
        self.assertIs(self.engine.spawn, before)
        self.write(None, text='{"exe": "fake-strata", "effort_position": "middle"}')   # a value the start refuses
        self.assertEqual(self.post()[0], 400)
        self.assertIs(self.engine.spawn, before)

    def test_an_engine_that_does_not_start_keeps_the_server_and_the_earlier_settings(self):
        before = self.engine.spawn
        with mock.patch.object(self.engine, "restart", side_effect=RuntimeError("no GPU found")):
            code, body = self.post()
        self.assertEqual(code, 500, body)
        self.assertIn("no GPU found", body["error"]["message"])
        self.assertEqual(self.engine.spawn, before)                  # the earlier command is back
        self.assertEqual(self.get("/v1/status")["concurrency"]["serving"], 4)   # the server is up

    def test_only_the_own_page_and_json_may_reload(self):
        self.assertEqual(self.post(headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post(headers={"Origin": "https://evil.example"})[0], 403)

    def test_no_run_config_is_404(self):
        self.svc.config_path = None
        self.assertEqual(self.post()[0], 404)

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read().decode())


class EngineSettings(unittest.TestCase):
    CFG = {"args": ["--pack", "/p"], "arch": "deepseek41", "env": {"OTHER": "x"}}

    def test_every_row_is_offered_and_saving_default_changes_nothing(self):
        view = {s["key"]: s for s in runconfig.view(dict(self.CFG), "x.json")["switches"]}
        for row in engine_switches.ROWS:
            self.assertIn(row[0], view)
            new, changed = runconfig.apply(dict(self.CFG), {row[0]: None})
            self.assertEqual((new, changed), (self.CFG, []), row[0])

    def test_a_value_is_written_and_taken_out(self):
        for key, value, want in (("DS4_FLOW", False, "0"), ("DS4_RING", 32, "32"), ("DS4_AHEAD", "2", "2")):
            new, changed = runconfig.apply(dict(self.CFG), {key: value})
            self.assertEqual((changed, new["env"][key], new["env"]["OTHER"]), ([key], want, "x"))
            self.assertEqual(runconfig.apply(new, {key: None})[0]["env"], self.CFG["env"])
        new, _ = runconfig.apply(dict(self.CFG), {"--no-expert-cache": False})
        self.assertIn("--no-expert-cache", new["args"])
        for key, bad in (("DS4_RING", 0), ("DS4_FLOW", "no"), ("STRATA_NOT_LISTED", "1")):
            with self.assertRaises(ValueError):
                runconfig.apply(dict(self.CFG), {key: bad})

    def test_not_offered_to_another_engine(self):
        keys = [s["key"] for s in runconfig.view({"args": [], "arch": "qwen4exp"}, "x.json")["switches"]]
        self.assertNotIn("DS4_FLOW", keys)


class ReloadNeeded(unittest.TestCase):
    def test_deepseek_takes_any_number_of_requests(self):
        cfg = {"args": ["--pack", "/p"], "arch": "deepseek41"}
        new, _ = runconfig.apply(dict(cfg), {"parallel": 12})
        self.assertEqual(new["parallel"], 12)
        self.assertNotIn("parallel", runconfig.apply(new, {"parallel": 1})[0])
        for bad in (0, 2.5, "3"):
            with self.assertRaises(ValueError):
                runconfig.apply(dict(cfg), {"parallel": bad})
        item = {s["key"]: s for s in runconfig.view(cfg, "x.json", 44)["switches"]}["parallel"]
        self.assertIn("fits 44.", item["help"])

    def test_a_typed_default_number_is_the_default(self):
        cfg = {"args": ["--pack", "/p"], "client_timeout_s": 90.0}
        new, changed = runconfig.apply(cfg, {"client_timeout_s": 60})
        self.assertEqual(changed, ["client_timeout_s"])
        self.assertNotIn("client_timeout_s", new)

    def test_reload_is_asked_for_only_after_a_change_it_applies(self):
        cfg = {"args": ["--pack", "/p"]}
        started = runconfig.reload_state(cfg)
        self.assertEqual(runconfig.reload_state(dict(cfg, aliases=["x"])), started)        # needs a full restart, not Reload
        self.assertNotEqual(runconfig.reload_state(dict(cfg, parallel=2)), started)
        changed, _ = runconfig.apply(dict(cfg, parallel=2), {"parallel": None})
        self.assertEqual(runconfig.reload_state(changed), started)                          # set back: nothing to apply


class SpawnFromFile(unittest.TestCase):
    def test_defaults_build_the_same_arguments_as_the_start(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-x.json"
            cfg = {"exe": "fake-strata", "args": ["--max-context", "4096", "--vision", "on"]}
            path.write_text(json.dumps(cfg), encoding="utf-8")
            spawn = engine_spawn_from_config(path, tok=None)
            self.assertEqual(spawn["spawn"][1], engine_args(dict(cfg)))
            self.assertEqual((spawn["requested"], spawn["dead_s"], spawn["timeout_s"]), (1, 60.0, 60.0))

    def test_multi_gpu_from_the_command_line_is_refused(self):
        with self.assertRaises(ValueError):
            engine_spawn_from_config("/nonexistent/strata.json", tok=None, overrides={"multi": True})


if __name__ == "__main__":
    unittest.main()
