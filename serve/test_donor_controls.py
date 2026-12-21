"""serve/test_donor_controls.py - the donor's controls: the About page's "Donor" rows (config "sequential": mode, sampling, step cap and
window), the "Donor engine" rows (stored under "sequential".donor_env and read by the donor's launch), and the donor's expert map on
the Monitor (serve/donor_map.py) from a fake donor on port 8121, with the server on port 8120.

    python -m unittest serve.test_donor_controls
"""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import donor_map, donor_switches, engine_switches, runconfig
from serve import step_trigger as ST
from serve.frontend import ChatTemplate
from serve.sequential import DEFAULT_DONOR_SAMPLING
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
MOCK_PORT, DONOR_PORT = 8120, 8121
DONOR_KEY = "donor-secret"
SEQ = {"model": "DeepSeek-V4.1-Flash", "donor_url": f"http://127.0.0.1:{DONOR_PORT}", "donor_key": DONOR_KEY,
       "donor_slot_dir": "/tmp/d", "host_slot_dir": "/tmp/h", "map_cmd": "/tmp/m.py"}
CFG = {"exe": "engine/strata.exe", "args": ["--pack", "data/packs/q2_0"], "model_name": "qwen3.8-flash-next-q2_0",
       "port": 8080, "host": "127.0.0.1", "api_key": "", "sampling": {"temperature": 0.7}}
RESIDENCY = {"v": 1, "time": 0, "layers": 2, "experts": 4, "round": 3, "swaps": 9, "quality_swaps": 0,
             "rows": ["0138", "2001"], "resident": 4}


class Rows(unittest.TestCase):
    def view_keys(self, cfg):
        return {s["key"]: s for s in runconfig.view(cfg, "x/strata-q2_0.json")["switches"]}

    def test_rows_only_with_a_donor(self):
        without = self.view_keys(CFG)
        self.assertNotIn("sequential.mode", without)
        self.assertNotIn("donor.DS4_RING", without)
        self.assertIn("donor_standin_only", without)                  # the existing row stays on every config
        with_seq = self.view_keys({**CFG, "sequential": SEQ})
        for k in ("sequential.mode", "sequential.donor_sampling.temperature", "sequential.donor_sampling.top_p",
                  "sequential.donor_sampling.min_p", "sequential.step.cap", "sequential.step.win", "donor.DS4_RING"):
            self.assertIn(k, with_seq)
        self.assertEqual(with_seq["donor_standin_only"]["group"], "donor")
        self.assertEqual(with_seq["donor.DS4_RING"]["group"], "donor_speed")
        self.assertNotIn("donor.--max-context", with_seq)            # the start-command rows are left out
        self.assertNotIn("donor.--no-expert-cache", with_seq)

    def test_placeholders_are_the_defaults(self):
        rows = self.view_keys({**CFG, "sequential": SEQ})
        self.assertEqual(rows["sequential.step.cap"]["default_value"], ST.CAP)
        self.assertEqual(rows["sequential.step.win"]["default_value"], ST.WIN)
        self.assertEqual(rows["sequential.donor_sampling.top_p"]["default_value"], DEFAULT_DONOR_SAMPLING["top_p"])
        self.assertEqual(rows["sequential.mode"]["default_text"], "sequential")
        self.assertEqual(rows["sequential.mode"]["restart"], "full")
        self.assertEqual(rows["donor.DS4_RING"]["restart"], "donor")
        self.assertEqual(rows["donor.DS4_RING"]["default_text"], "0")

    def test_donor_rows_are_the_donor_table(self):
        table = donor_switches.switches()
        self.assertEqual(len(table), 36)                              # the donor's 38 rows less the two start-command rows
        self.assertTrue(all(k.startswith("donor.") and s["block"] == "sequential" for k, s in table.items()))
        self.assertEqual(table["donor.DS4_AHEAD"]["values"], ("0", "2"))

    def test_every_donor_row_has_its_topic(self):
        table = donor_switches.switches()
        for k, s in table.items():
            with self.subTest(key=k):
                self.assertIn(s.get("topic"), donor_switches.TOPIC_ORDER)        # no row without a topic
                self.assertEqual(s["group"], donor_switches.GROUP_PREFIX + s["topic"])
        counts = {t: sum(1 for s in table.values() if s["topic"] == t) for t in donor_switches.TOPIC_ORDER}
        self.assertEqual(counts, {"speed": 15, "memory": 8, "learning": 6, "quality": 4, "serving": 3})
        self.assertEqual(sum(counts.values()), 36)

    def test_donor_topics_never_merge_with_host_topics(self):
        donor = {s["group"] for s in donor_switches.switches().values()}
        host = {s["group"] for s in engine_switches.switches().values()}
        host |= {s["group"] for k, s in runconfig.SWITCHES.items() if not k.startswith("donor.") and s.get("group")}
        self.assertEqual(donor, {"donor_" + t for t in donor_switches.TOPIC_ORDER})
        self.assertFalse(donor & host, donor & host)                  # e.g. host 'speed' and donor 'donor_speed' stay apart
        self.assertTrue({"speed", "memory"} <= host)                  # the names do coincide on the host: the prefix is what keeps them apart


class Save(unittest.TestCase):
    def test_step_and_sampling_save_and_refuse(self):
        cfg = {**CFG, "sequential": dict(SEQ)}
        new, changed = runconfig.apply(cfg, {"sequential.step.cap": 900, "sequential.donor_sampling.top_p": 0.9,
                                             "sequential.mode": "step", "sequential.donor_sampling.min_p": 0.05})
        self.assertEqual(changed, ["sequential.step.cap", "sequential.donor_sampling.top_p", "sequential.mode"])
        self.assertEqual(new["sequential"]["step"], {"cap": 900})
        self.assertEqual(new["sequential"]["donor_sampling"], {"top_p": 0.9})   # min_p at its default: taken out
        self.assertEqual(new["sequential"]["mode"], "step")
        self.assertEqual(new["sequential"]["donor_url"], SEQ["donor_url"])
        self.assertEqual(json.dumps(cfg["sequential"], sort_keys=True), json.dumps(SEQ, sort_keys=True))   # input untouched
        back, changed = runconfig.apply(new, {"sequential.step.cap": None, "sequential.donor_sampling.top_p": None,
                                              "sequential.mode": "sequential"})
        self.assertNotIn("step", back["sequential"])
        self.assertNotIn("donor_sampling", back["sequential"])
        for changes in ({"sequential.step.cap": 1.5}, {"sequential.step.cap": 0}, {"sequential.donor_sampling.top_p": 0},
                        {"sequential.donor_sampling.top_p": 1.5}, {"sequential.donor_sampling.temperature": -1},
                        {"sequential.mode": "park"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runconfig.apply(cfg, changes)
        with self.assertRaises(ValueError):                           # no donor in the file: the row refuses
            runconfig.apply(CFG, {"sequential.step.cap": 5})

    def test_donor_engine_rows_save_in_donor_env(self):
        cfg = {**CFG, "sequential": dict(SEQ)}
        new, changed = runconfig.apply(cfg, {"donor.DS4_RING": 4, "donor.DS4_LEND": False, "donor.DS4_AHEAD": "2"})
        self.assertEqual(changed, ["donor.DS4_RING", "donor.DS4_LEND", "donor.DS4_AHEAD"])
        self.assertEqual(new["sequential"]["donor_env"], {"DS4_RING": "4", "DS4_LEND": "0", "DS4_AHEAD": "2"})
        self.assertNotIn("DS4_RING", new.get("env", {}))              # the host's own environment is not touched
        got = {k: v for k, v in ((s["key"], s["value"]) for s in runconfig.view(new, "x")["switches"]) if k.startswith("donor.")}
        self.assertEqual(got["donor.DS4_RING"], 4.0)
        self.assertIs(got["donor.DS4_LEND"], False)
        self.assertEqual(got["donor.DS4_AHEAD"], "2")
        back, _ = runconfig.apply(new, {"donor.DS4_RING": None, "donor.DS4_LEND": None, "donor.DS4_AHEAD": None})
        self.assertNotIn("donor_env", back["sequential"])
        with self.assertRaises(ValueError):
            runconfig.apply(cfg, {"donor.DS4_AHEAD": "5"})
        with self.assertRaises(ValueError):
            runconfig.apply(cfg, {"donor.DS4_RING": 0.5})

    def test_save_and_load_keep_the_donor_object(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-q2_0.json"
            path.write_text(json.dumps(CFG), encoding="utf-8")
            cfg, _ = runconfig.apply({**CFG, "sequential": dict(SEQ)}, {"donor.DS4_RING": 3, "sequential.step.win": 40})
            runconfig.save(path, cfg)
            loaded = runconfig.load(path)
            self.assertEqual(loaded["sequential"]["donor_env"], {"DS4_RING": "3"})
            self.assertEqual(loaded["sequential"]["step"], {"win": 40})
            self.assertEqual(loaded["sequential"]["donor_url"], SEQ["donor_url"])

    def test_launch_env_reaches_the_donor(self):
        host = {"sequential": {**SEQ, "donor_env": {"DS4_RING": "4", "DS4_LEND": "0"}}}
        launched = {}

        def fake_launch(env):                                         # the donor's start: the env it is given
            launched.update(env)
        fake_launch(donor_switches.launch_env(host, {"DS4_RING": "0", "DS4_WARM": "1"}))
        self.assertEqual(launched, {"DS4_RING": "4", "DS4_WARM": "1", "DS4_LEND": "0"})
        self.assertEqual(donor_switches.launch_env({"exe": "x"}, {"A": "1"}), {"A": "1"})   # no donor rows: the launch's own env


class Http(unittest.TestCase):
    """The server on 8120 and a fake donor on 8121 (its /metrics, with the donor's key)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "strata-q2_0.json"
        self.path.write_text(json.dumps({**CFG, "sequential": dict(SEQ)}, indent=1), encoding="utf-8")
        self.donor_body = {"residency": RESIDENCY, "engine": {"expert_cache_mib": 1024, "ram_experts": 7}}
        self.donor_seen = []
        test = self

        class Donor(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                test.donor_seen.append(self.headers.get("Authorization"))
                if self.path != "/metrics":
                    self.send_error(404)
                    return
                body = json.dumps(test.donor_body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.donor = http.server.ThreadingHTTPServer(("127.0.0.1", DONOR_PORT), Donor)
        threading.Thread(target=self.donor.serve_forever, daemon=True).start()
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.config_path = str(self.path)
        self.svc.sequential = types.SimpleNamespace(cfg=types.SimpleNamespace(model=SEQ["model"]))
        self.httpd = serve(self.svc, host="127.0.0.1", port=MOCK_PORT)
        self.base = f"http://127.0.0.1:{MOCK_PORT}"

    def tearDown(self):
        if self.svc.donor_map is not None:
            self.svc.donor_map.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.donor.shutdown()
        self.donor.server_close()
        self.dir.cleanup()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.loads(r.read())

    def attach(self, fetch=None):
        self.svc.donor_map = donor_map.DonorMap(SEQ["donor_url"], DONOR_KEY, interval_s=0.2, timeout_s=2.0, fetch=fetch)
        for _ in range(100):                                          # the first poll is in the background
            if self.svc.donor_map.last or self.svc.donor_map.error:
                break
            threading.Event().wait(0.05)

    def test_residency_in_the_host_shape(self):
        self.attach()
        d = self.metrics()["engine"]["donor"]
        self.assertEqual(d["model"], SEQ["model"])
        r = d["residency"]
        self.assertEqual({k: r[k] for k in ("layers", "experts", "rows", "resident")},
                         {"layers": 2, "experts": 4, "rows": ["0138", "2001"], "resident": 4})
        self.assertEqual(d["vram_mib"], 1024)
        self.assertIsNone(d["ram_store_gb"])                          # the donor does not print it yet
        self.assertIsNone(d["error"])
        self.assertIn(f"Bearer {DONOR_KEY}", self.donor_seen)         # the donor's key is sent

    def test_no_drawable_map_says_so(self):
        self.donor_body = {"engine": {"expert_cache_mib": 512}}
        self.attach()
        d = self.metrics()["engine"]["donor"]
        self.assertIsNone(d["residency"])
        self.assertEqual(d["vram_mib"], 512)
        self.assertIn("no expert map", d["map_note"])

    def test_a_donor_that_does_not_answer(self):
        def down(url, key, timeout):
            raise OSError("refused")
        self.attach(fetch=down)
        d = self.metrics()["engine"]["donor"]
        self.assertIsNone(d["residency"])
        self.assertIn("refused", d["error"])

    def test_absent_without_a_donor_map(self):
        self.assertIsNone(self.svc.donor_map)
        self.assertNotIn("residency", (self.metrics()["engine"].get("donor") or {}))

    def test_probe_shape_from_the_fake_donor_directly(self):
        out = donor_map.shape({"residency": RESIDENCY, "engine": {"expert_cache_mib": 2048, "ram_store_gb": 12.5}})
        self.assertEqual(out["vram_mib"], 2048)
        self.assertEqual(out["ram_store_gb"], 12.5)
        self.assertIsNone(donor_map.shape({"residency": {"rows": "x"}})["residency"])

    def test_run_config_rows_over_http(self):
        req = urllib.request.Request(self.base + "/config", method="POST", data=json.dumps(
            {"set": {"sequential.step.cap": 800, "donor.DS4_RING": 2}}).encode(),
            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{MOCK_PORT}"})
        with contextlib.redirect_stdout(io.StringIO()):
            with urllib.request.urlopen(req, timeout=10) as r:
                out = json.loads(r.read())
        self.assertEqual(out["changed"], ["sequential.step.cap", "donor.DS4_RING"])
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["sequential"]["step"], {"cap": 800})
        self.assertEqual(saved["sequential"]["donor_env"], {"DS4_RING": "2"})
        self.assertEqual(saved["sequential"]["donor_url"], SEQ["donor_url"])


if __name__ == "__main__":
    unittest.main()
