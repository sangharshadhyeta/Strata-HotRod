"""The memory's tags through a real server: a harness sends strata_tags (body) or X-Strata-Tags (header); notes are logged under them and read back by them."""
import json
import os
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.memory import MemoryStore
from serve.memory_hook import MemoryHook
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


def http(base, path, body=None, headers=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **(headers or {})}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class TagsOverHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\nok", max_context=4096)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.dir = tempfile.mkdtemp()
        cls.svc.memory = MemoryHook(MemoryStore(cls.dir), min_cover=0.2)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        shutil.rmtree(cls.dir, ignore_errors=True)

    def chat(self, text, **extra):
        headers = extra.pop("headers", None)
        return http(self.base, "/v1/chat/completions", {"model": "strata", "messages": [{"role": "user", "content": text}], "max_tokens": 16, **extra}, headers)

    def test_a_turn_is_logged_under_the_tags_of_its_request_and_read_back_by_them(self):
        s, _ = self.chat("Project alpha database runs on port 5433 behind the proxy", strata_tags=["alpha"])
        self.assertEqual(s, 200)
        s, _ = self.chat("Beta cache listens on port 6543 inside the private cluster network", headers={"X-Strata-Tags": "beta, client-x"})
        self.assertEqual(s, 200)
        s, _ = self.chat("The shared style rule is four spaces and no tabs anywhere")
        notes = http(self.base, "/v1/memory/notes", {"all_tags": True})[1]["notes"]
        by_text = {n["text"].split()[0]: n["tags"] for n in notes}
        self.assertEqual(by_text, {"Project": ["alpha"], "Beta": ["beta", "client-x"], "The": []})
        q = {"query": "database cache port proxy cluster shared style rule four spaces"}
        self.assertEqual([n["text"].split()[0] for n in http(self.base, "/v1/memory/search", {**q, "tags": ["alpha"]})[1]["notes"]], ["Project", "The"])
        # the header is the default of a memory call, too
        got = http(self.base, "/v1/memory/search", q, {"X-Strata-Tags": "beta"})[1]["notes"]
        self.assertEqual(sorted(n["text"].split()[0] for n in got), ["Beta", "The"])
        self.assertEqual([n["text"].split()[0] for n in http(self.base, "/v1/memory/search", q)[1]["notes"]], ["The"])   # no tag: untagged only

    def test_a_bad_tag_is_refused(self):
        s, body = self.chat("hello there", strata_tags=["x" * 80])
        self.assertEqual(s, 400)
        s, body = self.chat("hello there", headers={"X-Strata-Tags": ",".join(str(i) for i in range(12))})
        self.assertEqual(s, 400)


if __name__ == "__main__":
    unittest.main()
