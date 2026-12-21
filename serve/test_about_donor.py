"""serve/test_about_donor.py - the About page's DeepSeek section: the donor's profile view (serve/step_mode.profile_view, read-only rows),
the locale keys in all nine locale files, and that every element the donor section's script reads exists in the page.

    python -m unittest serve.test_about_donor
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve import step_mode as SM

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
PROFILE = {"args": ["--max-context", "65536", "--eos", "1"],
           "env": {"DS4_RING": "32", "STRATA_ROUTE_WMAX": "0.2", "STRATA_DS4_SLOT_MIN": "1"}}
DS_KEYS = ["qwenBand", "dsBand", "dsEngine", "dsProfile", "dsProfileNote", "dsSwitches", "dsSwitchesNote", "dsDown", "dsUp",
           "dsStartsNext", "dsStartsAt", "dsDefault", "dsApplies", "dsNoSwitches"]


def seq_cfg(launch=True):
    cfg = {"model": "DeepSeek-V4.1-Flash", "donor_url": "http://127.0.0.1:8151", "profile": "solo",
           "donor_profiles": {"solo": PROFILE}, "step": {"cap": 300, "win": 8}, "record_dir": None}
    if launch:
        cfg["donor_launch"] = {"command": ["x"], "info": "/tmp/i.json", "log": "/tmp/l.log", "port": 8159,
                               "health_url": "http://127.0.0.1:8159/health", "health_model": "deepseek-v4.1-flash"}
    return cfg


class ProfileView(unittest.TestCase):
    def test_the_solo_profile_is_shown_without_the_donor_key(self):
        cfg = SM.StepConfig(dict(seq_cfg(), donor_key="secret-key"))
        v = SM.profile_view(cfg)
        self.assertEqual(v["name"], "solo")
        self.assertTrue(v["launch"])
        self.assertEqual(v["args"], PROFILE["args"])
        self.assertEqual(v["env"], PROFILE["env"])
        self.assertEqual(v["wmax"], "0.2")
        self.assertEqual((v["cap"], v["win"]), (300, 8))
        self.assertNotIn("secret-key", json.dumps(v))
        self.assertNotIn("command", json.dumps(v))            # the launcher's command is not shown

    def test_without_a_launcher_the_profile_is_empty_but_named(self):
        v = SM.profile_view(SM.StepConfig(seq_cfg(launch=False)))
        self.assertFalse(v["launch"])
        self.assertEqual(v["args"], [])
        self.assertEqual(v["env"], {})


class DonorName(unittest.TestCase):
    """The donor's name for the telemetry comes from the top-level key, else the sequential block's model (found 21 Dec)."""

    def test_the_sequential_model_names_the_donor_without_the_top_level_key(self):
        from serve.server import donor_model_of
        self.assertEqual(donor_model_of({"sequential": {"model": "DeepSeek-V4.1-Flash"}}), "DeepSeek-V4.1-Flash")
        self.assertEqual(donor_model_of({"donor_model": " Named ", "sequential": {"model": "Other"}}), "Named")
        self.assertIsNone(donor_model_of({}))
        self.assertIsNone(donor_model_of({"sequential": {"model": "  "}}))


class LocaleKeys(unittest.TestCase):
    def test_every_donor_section_key_is_in_all_nine_locales(self):
        files = sorted((WEB / "locales").glob("*.json"))
        self.assertEqual(len(files), 9)
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            missing = [k for k in DS_KEYS if f"about.{k}" not in d]
            self.assertEqual(missing, [], f.name)
            self.assertTrue(all(d[f"about.{k}"].strip() for k in DS_KEYS), f.name)


class PageIds(unittest.TestCase):
    def test_the_three_sections_and_their_elements_exist(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        app = (WEB / "app.js").read_text(encoding="utf-8")
        # the ids the sections' scripts look up with $("...") (renderDonorAbout, renderSwitches for both lists, the header bands)
        ids = ["about-common", "about-qwen", "about-ds", "about-ds-name", "about-qwen-name", "ds-state", "facts-ds", "facts-ds-profile",
               "ds-eng-card", "ds-eng-list", "ds-eng-file", "eng-list", "eng-card"]
        for i in ids:
            self.assertIn(f'id="{i}"', html, i)
        for i in ("about-ds-name", "about-qwen-name", "ds-eng-list", "ds-eng-card", "facts-ds-profile"):
            self.assertIn(f'"{i}"', app, i)
        # the three sections, each with one band; the donor's tiles are drawn by the same builder (renderSwitches) as the host's
        for cls in ("about-model--common", "about-model--qwen", "about-model--ds"):
            self.assertIn(f'class="about-model {cls}"', html, cls)
        self.assertEqual(html.count('class="about-band"'), 3)
        self.assertNotIn("ds-switches", html)


if __name__ == "__main__":
    unittest.main()
