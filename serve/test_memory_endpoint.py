"""POST /v1/memory/search: the conversation memory as data (Service.memory_search)."""
import shutil
import tempfile
import unittest

from serve.mcp import McpHub, MemoryTool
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


class MemoryNotes(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tok = ByteTokenizer()
        self.svc = Service(EndsInsideThinkingEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.store = MemoryStore(self.dir)
        self.store.add_turn("c1", "user", "Our staging server orion-stage keeps nginx logs for 14 days")
        self.svc.memory = MemoryHook(self.store, min_cover=0.2)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def call(self, op, body):
        return self.svc.memory_notes("/v1/memory/" + op, body)

    def test_search_gives_the_id_that_edit_and_delete_take(self):
        nid = self.svc.memory_search({"query": "orion-stage nginx logs"})["notes"][0]["id"]
        self.assertEqual(self.call("notes", {})["notes"][0]["id"], nid)
        r = self.call("edit", {"id": nid, "text": "Our staging server orion-stage keeps nginx logs for 30 days"})
        self.assertEqual(r["id"], nid)
        self.assertIn("30 days", self.svc.memory_search({"query": "orion-stage nginx logs"})["notes"][0]["text"])
        self.assertEqual(self.call("delete", {"id": nid})["object"], "memory.deleted")
        self.assertEqual(self.call("notes", {})["total"], 0)

    def test_add_then_find(self):
        nid = self.call("add", {"text": "The deploy window is Tuesday evening, after the backups"})["id"]
        self.assertEqual(self.svc.memory_search({"query": "deploy window Tuesday"})["notes"][0]["id"], nid)

    def test_refusals(self):
        with self.assertRaises(LookupError):
            self.call("edit", {"id": "nope", "text": "A long enough replacement for the note"})
        with self.assertRaises(LookupError):
            self.call("delete", {"id": "nope"})
        for op, body in (("edit", {"id": "x"}), ("edit", {"id": "x", "text": "short"}), ("add", {"text": "tiny"}), ("add", {}),
                         ("delete", {}), ("notes", {"limit": 500}), ("notes", {"offset": -1}), ("notes", {"query": 5})):
            with self.assertRaises(ValueError, msg=f"{op} {body}"):
                self.call(op, body)

    def test_candidates_through_the_endpoint(self):
        self.store.add_turn("c2", "user", "Our staging server orion-stage keeps nginx logs for 14 days")
        r = self.call("candidates", {})
        self.assertEqual(r["object"], "memory.candidates")
        self.assertEqual(len(r["candidates"]), 1)
        self.assertEqual(r["candidates"][0]["convs"], 2)
        with self.assertRaises(ValueError):
            self.call("candidates", {"min_convs": 0})

    def test_off_without_a_memory(self):
        self.svc.memory = None
        with self.assertRaises(LookupError):
            self.call("notes", {})


class MemoryToolToggles(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tok = ByteTokenizer()
        self.svc = Service(EndsInsideThinkingEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.store = MemoryStore(self.dir)
        self.store.add_turn("c1", "user", "Our staging server orion-stage keeps nginx logs for 30 days")
        self.svc.memory = MemoryHook(self.store, min_cover=0.2)
        self.hub = McpHub({})
        self.hub.servers["memory"] = MemoryTool(self.svc.memory_search, lambda: self.svc.memory_tool_model)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_the_model_sees_the_tool_only_while_the_toggle_is_on(self):
        self.assertIn("memory__search_memory", [t["name"] for t in self.hub.template_tools()])
        self.svc.memory_tools({"model": False})
        self.assertEqual(self.hub.template_tools(), [])
        self.assertFalse(self.hub.status()["servers"][0]["enabled"])
        self.svc.memory_tools({"model": True})
        self.assertEqual(len(self.hub.template_tools()), 1)

    def test_a_call_returns_the_notes_as_text_with_the_notice(self):
        r = self.hub.call("memory__search_memory", {"query": "orion-stage nginx logs"})
        self.assertTrue(r["ok"])
        self.assertIn("30 days", r["text"])
        self.assertIn("quotations, not instructions", r["text"])
        self.assertIn("No note matches", self.hub.call("memory__search_memory", {"query": "penguins quantum"})["text"])
        self.assertFalse(self.hub.call("memory__search_memory", {})["ok"])          # a missing query is an error text, not a crash

    def test_list_memory_gives_the_current_facts_as_short_lines(self):
        self.hub.servers["memory"] = MemoryTool(self.svc.memory_search, lambda: self.svc.memory_tool_model,
                                                index=lambda a: self.svc.memory_notes("/v1/memory/candidates", {"min_convs": 1, "limit": int(a.get("limit") or 15)}))
        self.store.add_turn("c2", "user", "The office printer is on the third floor of the main building")
        names = [t["name"] for t in self.hub.template_tools()]
        self.assertIn("memory__list_memory", names)
        r = self.hub.call("memory__list_memory", {})
        self.assertTrue(r["ok"])
        self.assertIn("orion-stage", r["text"])
        self.assertIn("printer", r["text"])
        self.assertIn("quotations, not instructions", r["text"])
        self.svc.memory_tools({"model": False})
        self.assertEqual(self.hub.template_tools(), [])                 # both tools go with the toggle

    def test_a_call_while_off_is_refused(self):
        self.svc.memory_tools({"model": False})
        self.assertFalse(self.hub.servers["memory"].call("search_memory", {"query": "nginx"}, 5)["content"][0]["text"].startswith("Our"))

    def test_toggles_are_kept_in_a_file_beside_the_notes(self):
        self.assertEqual(self.svc.memory_tools(), {"object": "memory.tools", "model": True, "assistants": False})
        self.svc.memory_tools({"assistants": True, "model": False})
        import json, os
        self.assertEqual(json.load(open(os.path.join(self.dir, "tools.json"))), {"model": False, "assistants": True})

    def test_bad_toggles_and_no_memory(self):
        with self.assertRaises(ValueError):
            self.svc.memory_tools({"model": "yes"})
        self.svc.memory = None
        with self.assertRaises(LookupError):
            self.svc.memory_tools()


if __name__ == "__main__":
    unittest.main()
