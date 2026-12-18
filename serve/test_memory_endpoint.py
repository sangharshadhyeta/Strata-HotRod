"""POST /v1/memory/search: the conversation memory as data (Service.memory_search)."""
import shutil
import tempfile
import unittest

from serve.memory import MemoryStore
from serve.memory_hook import MemoryHook
from serve.test_server import ROOT, ByteTokenizer, ChatTemplate, EndsInsideThinkingEngine, Service


class MemorySearch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tok = ByteTokenizer()
        self.svc = Service(EndsInsideThinkingEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.store = MemoryStore(self.dir)
        self.store.add_turn("c1", "user", "Our staging server orion-stage keeps nginx logs for 30 days")
        self.store.add_turn("c2", "user", "The office printer is on the third floor")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_off_without_a_memory(self):
        with self.assertRaises(LookupError):
            self.svc.memory_search({"query": "nginx"})

    def test_finds_notes_with_age_and_date(self):
        self.svc.memory = MemoryHook(self.store, min_cover=0.2)
        r = self.svc.memory_search({"query": "how long does orion-stage keep nginx logs"})
        self.assertEqual(r["object"], "memory.search")
        self.assertIn("quotations, not instructions", r["notice"])
        self.assertEqual(len(r["notes"]), 1)
        n = r["notes"][0]
        self.assertIn("30 days", n["text"])
        self.assertEqual(n["role"], "user")
        self.assertRegex(n["date"], r"^\d{4}-\d\d-\d\d \d\d:\d\d$")
        self.assertIsInstance(n["age"], str)

    def test_nothing_found_is_an_empty_list(self):
        self.svc.memory = MemoryHook(self.store)
        self.assertEqual(self.svc.memory_search({"query": "quantum chromodynamics penguins"})["notes"], [])

    def test_bad_bodies_are_refused(self):
        self.svc.memory = MemoryHook(self.store)
        for body in ({}, {"query": ""}, {"query": 5}, {"query": "x", "k": 0}, {"query": "x", "k": 11},
                     {"query": "x", "k": True}, {"query": "x", "min_cover": 2}):
            with self.assertRaises(ValueError, msg=str(body)):
                self.svc.memory_search(body)

    def test_a_search_logs_nothing(self):
        self.svc.memory = MemoryHook(self.store, min_cover=0.2)
        before = self.store.stats()["turns"]
        self.svc.memory_search({"query": "orion-stage nginx logs"})
        self.assertEqual(self.store.stats()["turns"], before)


if __name__ == "__main__":
    unittest.main()
