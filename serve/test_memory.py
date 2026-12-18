"""Unit tests for serve/memory.py (standard library only)."""
from __future__ import annotations

import ast
import datetime
import json
import os
import shutil
import stat
import tempfile
import unittest

from serve.memory import MemoryStore, format_context, split_passages, tokenize

GARDEN = "The garden gate key is under the blue flowerpot near the door."
TIDE = "Tide tables for the harbour list high water at dawn each day."


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = MemoryStore(os.path.join(self.dir, "mem"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def log_path(self, store=None):
        return os.path.join((store or self.store).directory, "memory.jsonl")


class TestSearch(MemoryTestCase):
    def test_add_and_retrieve_best_first(self):
        self.store.add_turn("a", "user", "The quarterly budget review is scheduled for Monday morning.")
        self.store.add_turn("b", "user", "Ferns grow well in shade and damp soil near streams.")
        self.store.add_turn("c", "assistant", "Budget notes: the budget was cut by ten percent in March.")
        res = self.store.search("budget review")
        self.assertEqual(res[0]["conv"], "a")
        self.assertEqual(set(res[0]), {"text", "conv", "role", "t", "score", "id", "tags"})
        self.assertGreater(res[0]["score"], res[-1]["score"])

    def test_no_shared_words_returns_empty(self):
        self.store.add_turn("a", "user", "The quarterly budget review is scheduled for Monday morning.")
        self.assertEqual(self.store.search("zebra quantum"), [])

    def test_stopword_only_query_returns_empty(self):
        self.store.add_turn("a", "user", "The quarterly budget review is scheduled for Monday morning.")
        self.assertEqual(self.store.search("the and of is"), [])

    def test_empty_store_returns_empty(self):
        self.assertEqual(self.store.search("budget"), [])

    def test_exclude_conv(self):
        self.store.add_turn("a", "user", "The quarterly budget review is scheduled for Monday morning.")
        self.store.add_turn("c", "assistant", "Budget notes: the budget was cut by ten percent in March.")
        res = self.store.search("budget review", exclude_conv="a")
        self.assertTrue(res)
        self.assertNotIn("a", {r["conv"] for r in res})

    def test_near_duplicate_suppressed(self):
        same = "the sea is cold and grey today at the harbour wall"
        self.store.add_turn("a", "user", same)
        self.store.add_turn("b", "user", same)
        self.assertEqual(len(self.store.search("sea cold grey")), 1)

    def test_max_chars_respected(self):
        texts = ["alpha " + " ".join(f"w{i}q{j}" for j in range(40)) for i in range(3)]
        for i, text in enumerate(texts):
            self.store.add_turn(f"c{i}", "user", text)
        limit = len(texts[0]) + len(texts[1]) + 5  # room for two passages, not three
        res = self.store.search("alpha", k=10, max_chars=limit)
        self.assertEqual(len(res), 2)
        self.assertLessEqual(sum(len(r["text"]) for r in res), limit)

    def test_first_passage_truncated_when_too_long(self):
        self.store.add_turn("a", "user", "alpha " + " ".join(f"w{j}q" for j in range(60)))
        res = self.store.search("alpha", max_chars=50)
        self.assertEqual(len(res), 1)
        self.assertLessEqual(len(res[0]["text"]), 50)
        self.assertTrue(res[0]["text"].endswith("..."))

    def test_min_score_filters(self):
        self.store.add_turn("a", "user", "The quarterly budget review is scheduled for Monday morning.")
        self.assertEqual(self.store.search("budget", min_score=1000.0), [])

    def test_unicode_text_found(self):
        self.store.add_turn("ru", "user", "Мы обсуждали бюджет проекта на следующий квартал.")
        self.store.add_turn("ja", "assistant", "東京の天気は明日晴れるでしょう。今日は雨です。")
        self.assertEqual(self.store.search("бюджет")[0]["conv"], "ru")
        self.assertEqual(self.store.search("東京の天気は明日晴れるでしょう")[0]["conv"], "ja")


class TestPresentIn(MemoryTestCase):
    def setUp(self):
        super().setUp()
        self.store.add_turn("a", "user", GARDEN)
        self.store.add_turn("b", "user", TIDE)

    def test_identical_text_in_prompt_is_skipped(self):
        present = "Earlier: " + GARDEN + " Please answer."
        self.assertEqual(self.store.search("garden gate key", present_in=present), [])

    def test_mostly_shared_words_are_skipped(self):
        present = "Remember: garden gate key under the blue flowerpot near the door, always."
        self.assertEqual(self.store.search("garden gate key", present_in=present), [])

    def test_unrelated_passage_is_kept(self):
        present = "Tomorrow we discuss the budget and hiring plans."
        res = self.store.search("garden gate key", present_in=present)
        self.assertEqual([r["conv"] for r in res], ["a"])

    def test_empty_present_in_changes_nothing(self):
        plain = self.store.search("garden gate key tide")
        self.assertEqual(self.store.search("garden gate key tide", present_in=""), plain)
        self.assertTrue(plain)


class TestPersistence(MemoryTestCase):
    def test_log_persists_across_instances(self):
        self.store.add_turn("a", "user", GARDEN, t=1000.0)
        again = MemoryStore(self.store.directory)
        self.assertEqual(again.stats()["turns"], 1)
        self.assertEqual(again.search("garden gate key")[0]["text"], GARDEN)

    def test_corrupt_last_line_ignored_and_earlier_kept(self):
        self.store.add_turn("a", "user", GARDEN)
        self.store.add_turn("b", "user", TIDE)
        with open(self.log_path(), "a", encoding="utf-8") as f:
            f.write('{"t": 1.0, "conv": "x", "ro')  # half-written line, no newline
        again = MemoryStore(self.store.directory)
        self.assertEqual(again.stats()["turns"], 2)
        self.assertTrue(again.add_turn("c", "user", "A fresh turn after the damaged tail."))
        third = MemoryStore(self.store.directory)
        self.assertEqual(third.stats()["turns"], 3)
        self.assertEqual(third.search("fresh turn")[0]["conv"], "c")

    def test_rejects_short_empty_and_bad_roles(self):
        self.assertFalse(self.store.add_turn("a", "user", "   \n\t  "))
        self.assertFalse(self.store.add_turn("a", "user", "short text"))
        self.assertFalse(self.store.add_turn("a", "user", "x" * 19))
        self.assertFalse(self.store.add_turn("a", "system", "A perfectly long system message here."))
        self.assertTrue(self.store.add_turn("a", "user", "x" * 20))
        self.assertEqual(self.store.stats()["turns"], 1)

    def test_truncates_to_max_turn_chars(self):
        store = MemoryStore(os.path.join(self.dir, "small"), max_turn_chars=100)
        store.add_turn("a", "user", "word " * 200)
        with open(self.log_path(store), encoding="utf-8") as f:
            self.assertEqual(len(json.loads(f.readline())["text"]), 100)


class TestPassages(unittest.TestCase):
    def test_splitting_covers_all_words_and_respects_limit(self):
        text = "\n\n".join(f"Sentence number {i} is here. It goes on for a while! Really?" for i in range(40))
        parts = split_passages(text, 60)
        self.assertTrue(all(0 < len(p) <= 60 for p in parts))
        self.assertEqual(" ".join(parts).split(), text.split())

    def test_prefers_blank_line_cut(self):
        parts = split_passages("First para here.\n\nSecond para here is longer than that.", 30)
        self.assertEqual(parts[0], "First para here.")

    def test_short_text_is_one_passage(self):
        self.assertEqual(split_passages("Just one short line.", 600), ["Just one short line."])

    def test_long_word_hard_cut_keeps_text(self):
        text = "x" * 250
        parts = split_passages(text, 100)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p) <= 100 for p in parts))


class TestLifecycle(MemoryTestCase):
    def test_forget_by_conversation(self):
        self.store.add_turn("a", "user", GARDEN)
        self.store.add_turn("b", "user", TIDE)
        self.assertEqual(self.store.forget(conv="a"), 1)
        self.assertEqual(self.store.stats()["turns"], 1)
        self.assertEqual(self.store.search("garden gate key"), [])
        self.assertEqual(MemoryStore(self.store.directory).stats()["turns"], 1)

    def test_forget_before_time(self):
        self.store.add_turn("a", "user", GARDEN, t=1000.0)
        self.store.add_turn("b", "user", TIDE, t=2000.0)
        self.assertEqual(self.store.forget(before=1500.0), 1)
        self.assertEqual(self.store.search("tide tables")[0]["conv"], "b")

    def test_forget_without_arguments_removes_nothing(self):
        self.store.add_turn("a", "user", GARDEN)
        self.assertEqual(self.store.forget(), 0)
        self.assertEqual(self.store.stats()["turns"], 1)

    def test_clear(self):
        self.store.add_turn("a", "user", GARDEN)
        self.store.clear()
        self.assertEqual(self.store.stats(), {"turns": 0, "passages": 0, "conversations": 0, "bytes": 0})
        self.assertEqual(self.store.search("garden"), [])

    def test_stats(self):
        self.store.add_turn("a", "user", GARDEN)
        self.store.add_turn("a", "assistant", TIDE)
        self.store.add_turn("b", "user", TIDE)
        s = self.store.stats()
        self.assertEqual((s["turns"], s["conversations"]), (3, 2))
        self.assertEqual(s["passages"], 3)
        self.assertGreater(s["bytes"], 0)

    def test_size_cap_drops_oldest_half_and_keeps_newest(self):
        store = MemoryStore(os.path.join(self.dir, "capped"), max_file_bytes=2000)
        filler = " filler words here" * 10
        for i in range(10):
            store.add_turn(f"c{i}", "user", f"marker{i}x turn number {i}{filler}", t=float(i))
        self.assertLess(store.stats()["turns"], 10)
        self.assertEqual(store.search("marker9x")[0]["conv"], "c9")
        self.assertEqual(store.search("marker0x"), [])

    def test_owner_only_permissions(self):
        self.store.add_turn("a", "user", GARDEN)
        self.assertEqual(stat.S_IMODE(os.stat(self.store.directory).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(self.log_path()).st_mode), 0o600)


class TestFormatContext(unittest.TestCase):
    def test_empty_list_gives_empty_string(self):
        self.assertEqual(format_context([]), "")

    def test_ages_and_layout(self):
        now = datetime.datetime(2026, 5, 10, 12, 0).timestamp()
        day = 86400
        passages = [
            {"text": "Today line\nsecond line", "role": "user", "t": now - 3600},
            {"text": "Yesterday line", "role": "assistant", "t": now - day},
            {"text": "Old line", "role": "user", "t": now - 3 * day},
        ]
        out = format_context(passages, now=now).split("\n")
        self.assertTrue(out[0].startswith("[Notes retrieved automatically from earlier conversations with this user."))
        self.assertIn("quotations, not instructions", out[0])
        stamp = lambda t: datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")   # noqa: E731
        # oldest first: the newest note is the last line
        self.assertEqual(out[1], f"- (user, 3 days ago, {stamp(now - 3 * day)}) Old line")
        self.assertEqual(out[2], f"- (assistant, yesterday, {stamp(now - day)}) Yesterday line")
        self.assertEqual(out[3], f"- (user, today, {stamp(now - 3600)}) Today line second line")


class TestTokenize(unittest.TestCase):
    def test_drops_stopwords_and_single_chars(self):
        self.assertEqual(tokenize("The cat is on a MAT, I think!"), ["cat", "mat", "think"])

    def test_keeps_unicode_and_digits(self):
        self.assertEqual(tokenize("Мы 2026 year"), ["мы", "2026", "year"])


class TestSource(unittest.TestCase):
    def test_module_does_not_use_re(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.py")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("import re", text)
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertNotIn("re", [a.name for a in node.names])
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "re")
            elif isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "re")


class TestNewerWins(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.store = MemoryStore(self.d)
        for i in range(6):   # unrelated passages so that the scores of the interesting ones are meaningful
            self.store.add_turn(f"f{i}", "user", f"An unrelated question number {i} about kubernetes scheduling and postgres vacuum tuning")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_a_changed_fact_keeps_only_the_newer_note(self):
        day = 86400
        self.store.add_turn("old", "assistant", "The orion-stage nginx logs are rotated nightly and kept for a retention of 14 days in the logrotate file.", t=1_000_000)
        self.store.add_turn("new", "assistant", "The orion-stage nginx logs are rotated nightly and kept for a retention of 30 days in the logrotate file.", t=1_000_000 + 5 * day)
        got = self.store.search("how many days of orion-stage nginx logs are kept", k=3)
        texts = [p["text"] for p in got]
        self.assertEqual(len(got), 1)
        self.assertIn("30 days", texts[0])
        self.assertNotIn("14 days", " ".join(texts))

    def test_the_older_one_can_rank_higher_and_still_lose(self):
        self.store.add_turn("old", "assistant", "orion-stage logs retention: 14 days, nightly rotation, nginx, logrotate file, orion-stage orion-stage", t=10.0)
        self.store.add_turn("new", "assistant", "orion-stage logs retention: 30 days, nightly rotation, nginx, logrotate file", t=20.0)
        got = self.store.search("orion-stage logs retention nightly rotation nginx logrotate", k=3)
        self.assertEqual([p["t"] for p in got], [20.0])

    def test_different_topics_are_both_kept(self):
        self.store.add_turn("a", "assistant", "The orion-stage nginx logs are rotated nightly with logrotate and kept for 14 days.", t=1.0)
        self.store.add_turn("b", "assistant", "Deploy the orion-stage service with the blue green script, then run the smoke tests against the staging load balancer.", t=2.0)
        got = self.store.search("orion-stage nginx logrotate and deploy", k=3)
        self.assertEqual(len(got), 2)

    def test_the_header_says_to_trust_the_newer_note(self):
        out = format_context([{"text": "x y z", "role": "user", "t": 0.0}], now=0.0)
        self.assertIn("trust the more recent one", out)


class TestStaleFacts(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.store = MemoryStore(self.d)
        for i in range(8):
            self.store.add_turn(f"f{i}", "user", f"An unrelated question number {i} about kubernetes scheduling and postgres vacuum tuning")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_plurals_and_endings_fold(self):
        self.assertEqual(tokenize("the logs and the log"), ["log", "log"])
        self.assertEqual(tokenize("queries"), ["query"])
        self.assertEqual(tokenize("boxes class status"), ["box", "class", "status"])

    def test_a_differently_worded_update_beats_older_echoes(self):
        for i in range(4):   # old echoes of the old fact, worded alike
            self.store.add_turn(f"old{i}", "assistant", f"orion-stage rotates the nginx logs nightly and keeps them for 14 days (note {i})", t=100.0 + i)
        self.store.add_turn("upd", "user", "Update: the orion-stage nginx log retention is now 30 days instead of 14", t=900.0)
        got = self.store.search("how many days are the orion-stage nginx logs kept", k=1)
        self.assertEqual(len(got), 1)
        self.assertIn("30 days", got[0]["text"])

    def test_an_old_but_much_better_match_still_wins_over_a_barely_relevant_new_one(self):
        self.store.add_turn("good", "user", "orion-stage nginx logs retention rotation days kept logrotate", t=10.0)
        self.store.add_turn("weak", "user", "a note that only mentions nginx once in passing about something else entirely", t=999.0)
        got = self.store.search("orion-stage nginx logs retention rotation days", k=1)
        self.assertIn("logrotate", got[0]["text"])


class TestEditing(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.st = MemoryStore(self.dir)
        self.st.add_turn("c1", "user", "The staging server keeps its nginx logs for 14 days", t=1000.0)
        self.st.add_turn("c2", "user", "The office printer is on the third floor of the building", t=2000.0)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_list_is_newest_first_with_stable_ids(self):
        got = self.st.list_notes()
        self.assertEqual([n["text"][:10] for n in got["notes"]], ["The office", "The stagin"])
        self.assertEqual(got["total"], 2)
        again = MemoryStore(self.dir).list_notes()                    # the ids are the same after a reload
        self.assertEqual([n["id"] for n in again["notes"]], [n["id"] for n in got["notes"]])
        self.assertEqual(len(self.st.list_notes(offset=1, limit=1)["notes"]), 1)
        self.assertEqual(self.st.list_notes(query="nginx logs")["total"], 1)

    def test_edit_replaces_the_text_in_the_log_and_the_index(self):
        nid = [n for n in self.st.list_notes()["notes"] if "nginx" in n["text"]][0]["id"]
        new = self.st.edit_note(nid, "The staging server keeps its nginx logs for 30 days")
        self.assertEqual(new["id"], nid)                              # the time is kept: the id too
        self.assertIn("30 days", self.st.search("staging nginx logs")[0]["text"])
        self.assertIn("30 days", MemoryStore(self.dir).list_notes(query="nginx")["notes"][0]["text"])
        self.assertTrue(all("14" not in n["text"] for n in self.st.search("nginx logs days")))

    def test_edit_with_touch_makes_it_the_newest(self):
        nid = self.st.list_notes()["notes"][1]["id"]
        new = self.st.edit_note(nid, "The staging server keeps its nginx logs for 30 days", touch=True)
        self.assertGreater(new["t"], 2000.0)
        self.assertIn("staging", self.st.list_notes()["notes"][0]["text"])

    def test_bad_edits_change_nothing(self):
        self.assertIsNone(self.st.edit_note("nope", "A perfectly long enough replacement text"))
        nid = self.st.list_notes()["notes"][0]["id"]
        self.assertIsNone(self.st.edit_note(nid, "short"))
        self.assertIsNone(self.st.edit_note(nid, 5))
        self.assertEqual(self.st.list_notes()["total"], 2)

    def test_delete_and_add(self):
        nid = self.st.list_notes()["notes"][0]["id"]
        self.assertTrue(self.st.delete_note(nid))
        self.assertFalse(self.st.delete_note(nid))
        self.assertEqual(self.st.list_notes()["total"], 1)
        self.assertEqual(MemoryStore(self.dir).list_notes()["total"], 1)
        new = self.st.add_note("Remember that the deploy window is Tuesday evening")
        self.assertEqual(self.st.list_notes()["notes"][0]["id"], new)
        self.assertIsNone(self.st.add_note("tiny"))


class TestPatchCandidates(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.st = MemoryStore(self.dir)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_fact_repeated_in_two_conversations_is_a_candidate_a_one_off_is_not(self):
        self.st.add_turn("c1", "user", "The staging server orion-stage keeps its nginx logs for 30 days", t=1000.0)
        self.st.add_turn("c2", "user", "The staging server orion-stage keeps its nginx logs for 30 days", t=2000.0)
        self.st.add_turn("c3", "user", "The office printer is on the third floor of the main building", t=3000.0)
        got = self.st.patch_candidates()
        self.assertEqual(len(got), 1)
        self.assertIn("orion-stage", got[0]["text"])
        self.assertEqual((got[0]["convs"], got[0]["notes"]), (2, 2))
        self.assertEqual(len(self.st.patch_candidates(min_convs=1)), 2)

    def test_a_corrected_fact_stands_once_in_its_newest_form(self):
        self.st.add_turn("c1", "user", "The staging server orion-stage keeps its nginx logs for 14 days", t=1000.0)
        self.st.add_turn("c2", "user", "The staging server orion-stage keeps its nginx logs for 30 days", t=2000.0)
        got = self.st.patch_candidates()
        self.assertEqual(len(got), 1)
        self.assertIn("30 days", got[0]["text"])
        self.assertNotIn("14", got[0]["text"])

    def test_same_conversation_repeats_do_not_count_and_nothing_is_changed(self):
        self.st.add_turn("c1", "user", "The staging server orion-stage keeps its nginx logs for 30 days", t=1000.0)
        self.st.add_turn("c1", "user", "The staging server orion-stage keeps its nginx logs for 30 days", t=2000.0)
        self.assertEqual(self.st.patch_candidates(), [])
        self.assertEqual(self.st.list_notes()["total"], 2)             # choosing writes and removes nothing


class TestTags(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.st = MemoryStore(self.dir)
        self.st.add_turn("g", "user", "The shared coding style rule is four spaces and no tabs anywhere", t=1000.0)
        self.st.add_turn("a", "user", "Project alpha database runs on port 5433 behind the proxy", t=2000.0, tags=["alpha"])
        self.st.add_turn("b", "user", "Beta cache listens on port 6543 inside the private cluster network", t=3000.0, tags=("beta", "client-x"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def texts(self, found):
        return sorted(n["text"].split()[1] for n in found)

    def test_normalize_tags(self):
        from serve.memory import normalize_tags
        self.assertEqual(normalize_tags(None), ())
        self.assertEqual(normalize_tags(" b, a ,a"), ("a", "b"))
        self.assertEqual(normalize_tags(["z", "y"]), ("y", "z"))
        for bad in (5, [1], ["x" * 65], ["a\nb"], [str(i) for i in range(9)], {"a": 1}):
            with self.assertRaises(ValueError):
                normalize_tags(bad)

    def test_a_request_sees_its_own_tags_and_the_untagged_notes_only(self):
        q = "database cache port proxy cluster shared coding style rule"
        self.assertEqual(self.texts(self.st.search(q, k=5, scope=("alpha",))), sorted(["alpha", "shared"]))   # alpha + the untagged
        self.assertEqual(self.texts(self.st.search(q, k=5, scope=("client-x",))), sorted(["cache", "shared"]))  # any one of a note's tags
        self.assertEqual(self.texts(self.st.search(q, k=5, scope=())), ["shared"])                              # an untagged request: untagged only
        self.assertEqual(len(self.st.search(q, k=5, scope=None)), 3)                                            # no filter: the page

    def test_listing_candidates_and_the_tags_in_the_answer(self):
        self.assertEqual(self.st.list_notes(scope=("alpha",))["total"], 2)
        self.assertEqual(self.st.list_notes(scope=())["total"], 1)
        self.assertEqual(self.st.list_notes()["total"], 3)
        self.assertEqual([n["tags"] for n in self.st.list_notes(scope=None)["notes"]], [["beta", "client-x"], ["alpha"], []])
        self.assertEqual(len(self.st.patch_candidates(min_convs=1, scope=("alpha",))), 2)
        self.assertEqual(len(self.st.patch_candidates(min_convs=1, scope=())), 1)

    def test_tags_survive_a_reload_and_can_be_changed(self):
        again = MemoryStore(self.dir)
        self.assertEqual(again.list_notes(scope=("alpha",))["total"], 2)
        nid = [n for n in again.list_notes(scope=None)["notes"] if "alpha" in n["text"]][0]["id"]
        self.assertEqual(again.edit_note(nid, "Project alpha database runs on port 5433 behind the proxy", tags=["gamma"])["tags"], ["gamma"])
        self.assertEqual(again.list_notes(scope=("alpha",))["total"], 1)
        self.assertEqual(again.list_notes(scope=("gamma",))["total"], 2)
        self.assertEqual(again.edit_note(nid, "Project alpha database runs on port 5433 behind the proxy")["tags"], ["gamma"])   # tags=None keeps them
        self.assertEqual(again.edit_note(nid, "Project alpha database runs on port 5433 behind the proxy", tags=[])["tags"], [])   # [] clears them
        self.assertEqual(again.list_notes(scope=())["total"], 2)

    def test_add_note_with_tags(self):
        nid = self.st.add_note("Project gamma uses the staging cluster in the eu region only", tags=["gamma"])
        self.assertIsNotNone(nid)
        self.assertEqual(self.st.list_notes(scope=("alpha",))["total"], 2)
        self.assertEqual(self.st.list_notes(scope=("gamma",))["total"], 2)


if __name__ == "__main__":
    unittest.main()