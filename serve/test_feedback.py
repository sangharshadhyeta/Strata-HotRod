"""serve/feedback.py and the /v1/feedback routes: labels for finished completions, and the preference pairs of the same prompt they make."""
import json
import os
import shutil
import stat
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.feedback import FeedbackLog, prompt_hash
from serve.frontend import ChatTemplate
from serve.memory import MemoryStore
from serve.memory_hook import MemoryHook
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
M1 = [{"role": "user", "content": "What is the capital of Australia?"}]
M2 = [{"role": "user", "content": "Name the largest planet in the solar system."}]


class Log(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.fb = FeedbackLog(self.dir, ring=3)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_accepted_and_rejected_answers_to_the_same_prompt_make_one_pair(self):
        self.fb.note("c1", M1, "Sydney", ()); self.fb.note("c2", M1, "Canberra", ())
        self.fb.record("c1", "rejected"); self.fb.record("c2", "accepted")
        got = self.fb.pairs()
        self.assertEqual([(p["chosen"], p["rejected"], p["source"]) for p in got], [("Canberra", "Sydney", "accepted-vs-rejected")])
        self.assertIn("What is the capital of Australia?", got[0]["prompt"])

    def test_an_edit_is_a_pair_of_the_edit_against_the_answer(self):
        self.fb.note("c1", M1, "Sydney", ())
        self.fb.record("c1", "edited", text="Canberra")
        self.assertEqual([(p["chosen"], p["rejected"], p["source"]) for p in self.fb.pairs()], [("Canberra", "Sydney", "edited")])

    def test_a_label_alone_is_not_a_pair(self):
        self.fb.note("c1", M1, "Canberra", ())
        self.fb.record("c1", "accepted")
        self.assertEqual(self.fb.pairs(), [])                     # an accepted answer with no rejected twin is never a training target
        self.assertEqual(self.fb.stats()["accepted"], 1)

    def test_answers_to_different_prompts_do_not_pair_and_identical_texts_are_not_pairs(self):
        self.fb.note("a", M1, "Canberra", ()); self.fb.note("b", M2, "Jupiter", ())
        self.fb.record("a", "accepted"); self.fb.record("b", "rejected")
        self.assertEqual(self.fb.pairs(), [])
        self.fb.note("c", M1, "Canberra", ()); self.fb.record("c", "rejected")
        self.assertEqual(self.fb.pairs(), [])                     # the same text on both sides

    def test_the_ring_forgets_and_a_label_can_carry_its_own_messages(self):
        for i in range(5):
            self.fb.note(f"c{i}", M1, f"answer {i}", ())
        with self.assertRaises(LookupError):
            self.fb.record("c0", "rejected")                      # left the ring (3 are kept)
        rec = self.fb.record("c0", "rejected", messages=M1, answer="old answer")
        self.assertEqual(rec["answer"], "old answer")
        self.assertEqual(rec["hash"], prompt_hash(M1))

    def test_bad_labels_and_a_missing_edit_are_refused(self):
        self.fb.note("c1", M1, "x", ())
        for kw in ({"label": "great"}, {"label": "edited"}, {"label": "edited", "text": "  "}):
            with self.assertRaises(ValueError):
                self.fb.record("c1", **kw)

    def test_tags_scope_the_pairs_and_the_file_is_private_and_kept(self):
        self.fb.note("a", M1, "Sydney", ("alpha",)); self.fb.note("b", M1, "Canberra", ("alpha",))
        self.fb.record("a", "rejected"); self.fb.record("b", "accepted")
        self.assertEqual(len(self.fb.pairs(scope=("alpha",))), 1)
        self.assertEqual(len(self.fb.pairs(scope=("beta",))), 0)
        self.assertEqual(len(self.fb.pairs(scope=())), 0)
        self.assertEqual(len(self.fb.pairs(scope=None)), 1)
        self.assertEqual(stat.S_IMODE(os.stat(self.fb.path).st_mode), 0o600)
        again = FeedbackLog(self.dir)
        self.assertEqual(len(again.pairs(scope=None)), 1)         # on disk, not only in memory

    def test_the_file_drops_its_oldest_half_when_it_is_too_big(self):
        fb = FeedbackLog(self.dir, max_file_bytes=3000)
        for i in range(12):
            fb.note(f"x{i}", M1, "a" * 200, ()); fb.record(f"x{i}", "accepted")
        self.assertLess(os.path.getsize(fb.path), 3000 + 600)
        self.assertGreater(fb.stats()["labels"], 0)


class Over(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\nCanberra", max_context=4096)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.dir = tempfile.mkdtemp()
        cls.svc.memory = MemoryHook(MemoryStore(cls.dir), min_cover=0.2)
        cls.svc.feedback = FeedbackLog(cls.dir)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown(); cls.httpd.server_close()
        shutil.rmtree(cls.dir, ignore_errors=True)

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_a_completion_id_is_enough_to_label_it_and_the_labels_make_pairs(self):
        s, a = self.post("/v1/chat/completions", {"model": "m", "messages": M1, "max_tokens": 16, "strata_tags": ["alpha"]})
        self.assertEqual(s, 200)
        ida = a["id"]
        s, rec = self.post("/v1/feedback", {"id": ida, "label": "edited", "text": "Canberra, the federal capital"})
        self.assertEqual((s, rec["label"], rec["tags"]), (200, "edited", ["alpha"]))           # the tags of the request that made it
        s, p = self.post("/v1/feedback/pairs", {"tags": ["alpha"]})
        self.assertEqual(s, 200)
        self.assertEqual([(x["chosen"], x["source"]) for x in p["pairs"]], [("Canberra, the federal capital", "edited")])
        s, p = self.post("/v1/feedback/pairs", {})
        self.assertEqual(p["pairs"], [])                                                        # an untagged request does not see alpha's pairs
        self.assertEqual(self.post("/v1/feedback", {"id": "chatcmpl-nope", "label": "accepted"})[0], 404)
        self.assertEqual(self.post("/v1/feedback", {"id": ida, "label": "meh"})[0], 400)
        self.assertEqual(self.post("/v1/feedback", {"id": ida, "label": "accepted"}, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.post("/v1/feedback/pairs", {"limit": 0})[0], 400)


if __name__ == "__main__":
    unittest.main()
