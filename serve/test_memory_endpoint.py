"""POST /v1/memory/search: the conversation memory as data (Service.memory_search)."""
import os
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
        got = self.svc.memory_tools()
        self.assertEqual((got["object"], got["model"], got["assistants"]), ("memory.tools", True, False))
        self.svc.memory_tools({"assistants": True, "model": False})
        import json, os
        saved = json.load(open(os.path.join(self.dir, "tools.json")))
        self.assertEqual((saved["model"], saved["assistants"]), (False, True))

    def test_bad_toggles_and_no_memory(self):
        with self.assertRaises(ValueError):
            self.svc.memory_tools({"model": "yes"})
        self.svc.memory = None
        with self.assertRaises(LookupError):
            self.svc.memory_tools()


class FactsSync(unittest.TestCase):
    """The server rewrites the engine's facts file when a note is added, edited or deleted."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tok = ByteTokenizer()
        self.svc = Service(EndsInsideThinkingEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.store = MemoryStore(self.dir)
        self.svc.memory = MemoryHook(self.store)
        self.svc.facts_path = os.path.join(self.dir, "facts.bin")
        self.svc.facts_min_convs = 2

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def facts(self):
        from serve import facts_file
        return facts_file.read(self.svc.facts_path, 248320)[0] if os.path.exists(self.svc.facts_path) else None

    def test_a_note_added_by_hand_is_a_fact_at_once_and_follows_edit_and_delete(self):
        r = self.svc.memory_notes("/v1/memory/add", {"text": "The staging server orion-stage keeps its nginx logs for 14 days"})
        self.assertEqual(len(self.facts()), 1)
        nid = r["id"]
        self.svc.memory_notes("/v1/memory/edit", {"id": nid, "text": "The staging server orion-stage keeps its nginx logs for 30 days"})
        got = self.facts()
        self.assertEqual(len(got), 1)
        self.assertEqual(bytes(got[0]).decode(), "The staging server orion-stage keeps its nginx logs for 30 days")
        self.svc.memory_notes("/v1/memory/delete", {"id": nid})
        self.assertEqual(self.facts(), [])

    def test_a_turn_said_once_is_not_a_fact_but_said_in_two_conversations_it_is(self):
        self.store.add_turn("c1", "user", "Our staging server orion-stage keeps its nginx logs for 30 days")
        self.svc.facts_sync()
        self.assertEqual(self.facts(), [])
        self.store.add_turn("c2", "user", "Our staging server orion-stage keeps its nginx logs for 30 days")
        self.svc.facts_sync()
        self.assertEqual(len(self.facts()), 1)

    def test_nothing_is_rewritten_when_the_notes_did_not_change(self):
        self.svc.memory_notes("/v1/memory/add", {"text": "The staging server orion-stage keeps its nginx logs for 14 days"})
        t = os.stat(self.svc.facts_path).st_mtime_ns
        self.svc.facts_sync()
        self.svc.facts_sync(force=True)             # even a forced one finds the same bytes and writes nothing
        self.assertEqual(os.stat(self.svc.facts_path).st_mtime_ns, t)

    def test_the_facts_switch_empties_and_refills_the_file_at_once_and_is_kept(self):
        self.svc.memory_notes("/v1/memory/add", {"text": "The staging server orion-stage keeps its nginx logs for 14 days"})
        self.assertEqual(len(self.facts()), 1)
        r = self.svc.memory_tools({"facts": False})
        self.assertEqual((r["facts"], r["facts_enabled"]), (False, True))
        self.assertEqual(self.facts(), [])                         # nothing is drafted or biased: the engine reads the empty file before its next request
        self.svc.memory_tools({"facts": True})
        self.assertEqual(len(self.facts()), 1)
        import json
        self.assertEqual(json.load(open(os.path.join(self.dir, "tools.json")))["facts"], True)

    def test_the_minimum_number_of_conversations_is_a_setting(self):
        self.store.add_turn("c1", "user", "Our staging server orion-stage keeps its nginx logs for 30 days")
        self.assertEqual(self.facts(), None)
        self.svc.memory_tools({"facts_min_convs": 1})              # said once is enough now
        self.assertEqual(len(self.facts()), 1)
        self.svc.memory_tools({"facts_min_convs": 2})
        self.assertEqual(self.facts(), [])
        for bad in (0, 21, True, "2"):
            with self.assertRaises(ValueError):
                self.svc.memory_tools({"facts_min_convs": bad})
        with self.assertRaises(ValueError):
            self.svc.memory_tools({"facts": "yes"})

    def test_off_without_a_path_or_a_memory(self):
        self.svc.facts_path = None
        self.svc.memory_notes("/v1/memory/add", {"text": "The staging server orion-stage keeps its nginx logs for 14 days"})
        self.assertFalse(os.path.exists(os.path.join(self.dir, "facts.bin")))


class MemoryTagsThroughTheServer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tok = ByteTokenizer()
        self.svc = Service(EndsInsideThinkingEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.store = MemoryStore(self.dir)
        self.svc.memory = MemoryHook(self.store, min_cover=0.2)
        self.svc.facts_path = os.path.join(self.dir, "facts.bin")
        self.svc.facts_min_convs = 1

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_add_search_and_list_by_tag(self):
        self.svc.memory_notes("/v1/memory/add", {"text": "Project alpha database runs on port 5433 behind the proxy", "tags": ["alpha"]})
        self.svc.memory_notes("/v1/memory/add", {"text": "Beta cache listens on port 6543 inside the private cluster network", "tags": "beta"})
        q = {"query": "database cache port proxy cluster"}
        self.assertEqual([n["text"].split()[1] for n in self.svc.memory_search({**q, "tags": ["alpha"]})["notes"]], ["alpha"])
        self.assertEqual([n["text"].split()[0] for n in self.svc.memory_search({**q, "tags": ["beta"]})["notes"]], ["Beta"])
        self.assertEqual(self.svc.memory_search({**q, "tags": ["alpha"]})["notes"][0]["tags"], ["alpha"])
        self.assertEqual(self.svc.memory_search(q)["notes"], [])                                  # no tag: only untagged notes
        self.assertEqual(len(self.svc.memory_search({**q, "all_tags": True})["notes"]), 2)       # the page's view
        self.assertEqual(self.svc.memory_notes("/v1/memory/notes", {"tags": ["beta"]})["total"], 1)
        self.assertEqual(self.svc.memory_notes("/v1/memory/notes", {"all_tags": True})["total"], 2)

    def test_the_tags_of_the_request_are_the_default(self):
        self.svc.memory_notes("/v1/memory/add", {"text": "Project alpha database runs on port 5433 behind the proxy", "tags": ["alpha"]})
        self.svc.request_tags.tags = ("alpha",)                    # what the server sets from strata_tags / X-Strata-Tags
        try:
            self.assertEqual(len(self.svc.memory_search({"query": "database port proxy"})["notes"]), 1)
            added = self.svc.memory_notes("/v1/memory/add", {"text": "Project alpha cron runs every night at two in the morning"})
            self.assertEqual(self.store.list_notes(scope=None)["notes"][0]["tags"], ["alpha"])
        finally:
            self.svc.request_tags.tags = ()
        self.assertEqual(self.svc.memory_search({"query": "database port proxy"})["notes"], [])

    def test_a_bad_tag_is_a_value_error(self):
        with self.assertRaises(ValueError):
            self.svc.memory_search({"query": "x y z", "tags": [1]})

    def test_the_turns_of_a_tagged_request_are_logged_with_the_tag_and_never_become_facts(self):
        self.svc.memory.record([{"role": "user", "content": "Project alpha database runs on port 5433 behind the proxy"}], "ok", tags=("alpha",))
        self.svc.memory.record([{"role": "user", "content": "Project alpha database runs on port 5433 behind the proxy now"}], "ok", tags=("alpha",))
        self.svc.facts_sync(force=True)
        from serve import facts_file
        self.assertEqual(facts_file.read(self.svc.facts_path, 248320)[0], [])                    # a project's notes are not in the shared facts file
        self.svc.memory_notes("/v1/memory/add", {"text": "The shared style rule is four spaces and no tabs anywhere"})
        self.assertEqual(len(facts_file.read(self.svc.facts_path, 248320)[0]), 1)


if __name__ == "__main__":
    unittest.main()
