"""serve/test_web_i18n.py - the web page's translations (serve/web/locales) and the route that serves them.

    python -m unittest serve.test_web_i18n -v

Catalogs: every file parses, has exactly the English keys, and keeps each {placeholder} of the English text. Every
key the page uses is in en.json, and every key in en.json is used. The route serves /web/locales/<code>.json and
refuses traversal, other names and other types. The JavaScript tests in serve/web_tests run here too when node is
installed (node --test).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
LOCALES = WEB / "locales"
CODES = ["de", "es", "fa", "fr", "ja", "ko", "pt", "ru", "zh"]
PLACEHOLDER = re.compile(r"\{(\w+)\}")
# the page's own keys: tr("key", ...) in the scripts, data-i18n*="key" in the HTML
TR_KEY = re.compile(r'\btr\(\s*"([^"]+)"')
DATA_KEY = re.compile(r'data-i18n(?:-title|-label|-placeholder)?="([^"]+)"')


def page_keys() -> set[str]:
    """The keys the page code uses. i18n.js is skipped: its header comment has examples, not uses."""
    used = set()
    for path in sorted(list(WEB.glob("*.js")) + list(WEB.glob("*.html"))):
        if path.name == "i18n.js":
            continue
        text = path.read_text(encoding="utf-8")
        used.update(TR_KEY.findall(text))
        used.update(DATA_KEY.findall(text))
    return used


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def forms(value) -> list[str]:
    """The text of a key: one string, or every form of a plural (one, few, many, other...)."""
    return list(value.values()) if isinstance(value, dict) else [value]


class Catalogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.en = load(LOCALES / "en.json")
        cls.cat = {code: load(LOCALES / f"{code}.json") for code in CODES}

    def test_the_files_are_the_languages_the_page_offers(self):
        found = sorted(p.stem for p in LOCALES.glob("*.json"))
        self.assertEqual(found, sorted(CODES + ["en"]))

    def test_every_value_is_text_or_a_plural_of_text(self):
        for code, data in [("en", self.en), *self.cat.items()]:
            self.assertIsInstance(data, dict, code)
            for key, value in data.items():
                with self.subTest(lang=code, key=key):
                    self.assertIsInstance(value, (str, dict))
                    for form in forms(value):
                        self.assertIsInstance(form, str)
                        self.assertTrue(form.strip(), "an empty translation")

    def test_plurals_have_an_other_form(self):
        for code, data in self.cat.items():
            for key, value in data.items():
                if isinstance(value, dict):
                    with self.subTest(lang=code, key=key):
                        self.assertIn("other", value)

    def test_same_keys_as_english(self):
        for code, data in self.cat.items():
            with self.subTest(lang=code):
                self.assertEqual(set(data), set(self.en), f"{code}: missing {sorted(set(self.en) - set(data))[:5]} "
                                                          f"extra {sorted(set(data) - set(self.en))[:5]}")

    def test_placeholders_match_english(self):
        for key, english in self.en.items():
            want = set().union(*(PLACEHOLDER.findall(f) for f in forms(english)))
            for code, data in self.cat.items():
                with self.subTest(lang=code, key=key):
                    got = set().union(*(PLACEHOLDER.findall(f) for f in forms(data[key])))
                    self.assertEqual(got, want)

    def test_every_key_the_page_uses_is_in_english(self):
        used = page_keys()
        self.assertTrue(used, "no keys found: the patterns are wrong")
        missing = sorted(used - set(self.en))
        self.assertEqual(missing, [], "keys used by the page but not in en.json")

    def test_every_english_key_is_used(self):
        unused = sorted(set(self.en) - page_keys())
        self.assertEqual(unused, [], "keys in en.json that no page code uses")


class Route(unittest.TestCase):
    """GET /web/locales/<name>: the real server handler, with the mock engine (no GPU, no download)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ["</think>\n\nhi"], max_context=8192), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def get(self, path):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path), timeout=10) as r:
                return r.status, r.headers.get("Content-Type", ""), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def test_a_catalog_is_served_as_json(self):
        code, ctype, body = self.get("/web/locales/de.json")
        self.assertEqual(code, 200)
        self.assertIn("application/json", ctype)
        self.assertEqual(json.loads(body), load(LOCALES / "de.json"))

    def test_traversal_and_other_names_are_refused(self):
        for path in ("/web/locales/..%2Fen.json", "/web/locales/..%5Cen.json", "/web/locales/sub%2Fen.json",
                     "/web/locales/../i18n.js", "/web/locales/xx.json", "/web/locales/en.txt",
                     "/web/locales/", "/web/locales/.json", "/web/locales/en.json%00.js",
                     "/web/en.json", "/web/locales/en.json/x", "/web/locales/C:en.json"):
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 404)

    def test_offline_math_assets(self):
        base = "/web/vendor/katex/dist/"
        for name, mime in (("katex.min.css", "text/css"), ("katex.min.js", "javascript"),
                           ("fonts/KaTeX_Main-Regular.woff2", "font/woff2")):
            code, content_type, body = self.get(base + name)
            self.assertEqual(code, 200)
            self.assertIn(mime, content_type)
            self.assertTrue(body)

    def test_scripts_still_only_from_their_types(self):
        self.assertEqual(self.get("/web/i18n.js")[0], 200)
        self.assertEqual(self.get("/web/i18n.html")[0], 404)


class NodeSuites(unittest.TestCase):
    """The JavaScript tests for the page (serve/web_tests), run with node's own test runner."""

    def test_node_tests_pass(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        files = sorted(str(p) for p in (ROOT / "serve" / "web_tests").glob("*.test.js"))
        self.assertTrue(files)
        r = subprocess.run([node, "--test", *files], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
