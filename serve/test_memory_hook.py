"""serve/test_memory_hook.py - the memory hook: one retrieval per conversation, the same block on every turn, the block in the first user message,
nothing read twice, turns logged.

    python -m unittest serve.test_memory_hook
"""
from __future__ import annotations

import shutil
import tempfile
import unittest

from serve.memory import MemoryStore
from serve.memory_hook import MemoryHook, SEPARATOR, text_of


class Hook(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.store = MemoryStore(self.d)
        self.store.add_turn("old", "user", "How do I rotate the nginx logs on the staging server every night?")
        self.store.add_turn("old", "assistant", "Use logrotate with a nightly cron entry for the nginx log directory on the staging server.")
        for i, topic in enumerate(("kubernetes pod scheduling", "postgres vacuum tuning", "python packaging wheels", "terraform state locking", "redis eviction policies")):
            self.store.add_turn(f"filler{i}", "user", f"Some unrelated earlier question about {topic} and how it behaves in production")
        self.hook = MemoryHook(self.store, k=3, min_cover=0.2, log_answers=True)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_block_goes_into_the_first_user_message_and_is_frozen(self):
        m1 = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Remind me how to rotate nginx logs on staging"}]
        out1, info1 = self.hook.augment(m1)
        self.assertIsNotNone(info1)
        self.assertTrue(info1["fresh"])
        self.assertEqual(out1[0], m1[0])                                   # the system message is untouched
        self.assertIn("logrotate", out1[1]["content"])
        self.assertIn(SEPARATOR, out1[1]["content"])
        self.assertTrue(out1[1]["content"].endswith("Remind me how to rotate nginx logs on staging"))
        self.assertEqual(m1[1]["content"], "Remind me how to rotate nginx logs on staging")   # the caller's list is not changed
        # the next turn of the SAME conversation: the client resends the history; the block is the same bytes, not a new retrieval
        m2 = m1 + [{"role": "assistant", "content": "Use logrotate."}, {"role": "user", "content": "And how do I test the cron entry? Something about backups"}]
        out2, info2 = self.hook.augment(m2)
        self.assertFalse(info2["fresh"])
        self.assertEqual(out2[1]["content"], out1[1]["content"])
        self.assertEqual(info2["key"], info1["key"])

    def test_a_conversation_that_opens_with_hi_is_not_shut_out(self):
        hi = [{"role": "user", "content": "hi"}]
        out, info = self.hook.augment(hi)
        self.assertIs(out, hi)
        self.assertIsNone(info)                                            # nothing for "hi": and nothing is frozen
        t2 = hi + [{"role": "assistant", "content": "Hello! How can I help?"}, {"role": "user", "content": "Remind me how I rotate the nginx logs on staging"}]
        out2, info2 = self.hook.augment(t2)
        self.assertIsNotNone(info2)
        self.assertEqual(info2["message"], 2)                              # attached to THIS turn's user message
        self.assertEqual(out2[0], t2[0])                                   # the messages before it are untouched: the prompt cache keeps them
        self.assertEqual(out2[1], t2[1])
        self.assertIn("logrotate", out2[2]["content"])
        t3 = t2 + [{"role": "assistant", "content": "Use logrotate."}, {"role": "user", "content": "and then?"}]
        out3, info3 = self.hook.augment(t3)
        self.assertFalse(info3["fresh"])
        self.assertEqual(out3[:3], out2[:3])                               # the same bytes, on the same message, on every later turn
        self.assertEqual(out3[3:], t3[3:])

    def test_nothing_relevant_changes_nothing_and_asks_again_next_turn(self):
        m = [{"role": "user", "content": "Tell me a joke about penguins and quantum chromodynamics"}]
        out, info = self.hook.augment(m)
        self.assertIs(out, m)
        self.assertIsNone(info)
        self.assertEqual(len(self.hook._blocks), 0)

    def test_a_block_is_forgotten_after_the_idle_time(self):
        h = MemoryHook(self.store, min_cover=0.05, ttl_s=0.0)
        m = [{"role": "user", "content": "Remind me how to rotate nginx logs on staging"}]
        _, info = h.augment(m)
        self.assertTrue(info["fresh"])
        _, info2 = h.augment(m)
        self.assertTrue(info2["fresh"])                                    # idle for longer than the limit: the same opening words are a new conversation

    def test_the_current_conversation_and_text_in_the_prompt_are_not_retrieved(self):
        first = [{"role": "user", "content": "How do I rotate the nginx logs on the staging server every night?"}]
        key = MemoryHook.conv_key(first)
        self.assertEqual(key, MemoryHook.conv_key(first + [{"role": "assistant", "content": "x"}]))
        self.store.add_turn(key, "assistant", "The current conversation already said: use logrotate with a nightly cron entry for nginx staging.")
        out, info = self.hook.augment(first)
        self.assertNotIn("The current conversation already said", out[0]["content"])   # exclude_conv
        pasted = [{"role": "user", "content": "Use logrotate with a nightly cron entry for the nginx log directory on the staging server. Explain this to me."}]
        out, info = self.hook.augment(pasted)
        notes = out[0]["content"].split(SEPARATOR)[0] if info else ""
        self.assertNotIn("Use logrotate with a nightly cron entry for the nginx log directory", notes)   # already in the prompt: not read twice

    def test_list_content_and_disabled_paths(self):
        parts = [{"type": "text", "text": "rotate the nginx logs on staging please"}, {"type": "image", "source": "x"}]
        out, info = self.hook.augment([{"role": "user", "content": parts}])
        self.assertIsNotNone(info)
        self.assertEqual(out[0]["content"][1:], parts)                     # the original parts follow the note block
        self.assertEqual(out[0]["content"][0]["type"], "text")
        self.assertEqual(self.hook.augment([{"role": "system", "content": "only a system message"}]), ([{"role": "system", "content": "only a system message"}], None))
        self.assertEqual(text_of(parts), "rotate the nginx logs on staging please")

    def test_record_logs_the_last_user_message_and_the_answer(self):
        msgs = [{"role": "user", "content": "First question about deploying the billing service to production"},
                {"role": "assistant", "content": "ignored earlier answer"},
                {"role": "user", "content": "Second question about rolling back the billing deployment safely"}]
        self.assertTrue(self.hook.record(msgs, "Roll back by redeploying the previous image tag and then checking the health endpoint."))
        found = self.store.search("rolling back billing deployment", k=5)
        texts = " ".join(p["text"] for p in found)
        self.assertIn("Second question", texts)
        self.assertIn("redeploying the previous image tag", texts)
        self.assertNotIn("First question", texts)                          # only the newest user turn is logged
        self.assertFalse(self.hook.record([{"role": "system", "content": "x"}], "an answer long enough to count"))

    def test_the_frozen_blocks_are_bounded(self):
        h = MemoryHook(self.store, max_convs=3, min_cover=0.2)
        for i in range(6):
            h.augment([{"role": "user", "content": f"conversation number {i} about nginx logs rotation on staging"}])
        self.assertLessEqual(len(h._blocks), 3)


class Defaults(unittest.TestCase):
    def test_answers_are_not_logged_by_default_and_notes_are_found_in_a_small_memory(self):
        d = tempfile.mkdtemp()
        try:
            store = MemoryStore(d)
            hook = MemoryHook(store)                                       # the defaults
            self.assertTrue(hook.record([{"role": "user", "content": "Please remember that our staging server orion-stage keeps nginx logs for 14 days"}],
                                        "I do not have any information about orion-stage, sorry about that"))
            self.assertEqual(store.stats()["turns"], 1)                    # only the user's turn
            out, info = hook.augment([{"role": "user", "content": "How long does orion-stage keep its nginx logs?"}])
            self.assertIsNotNone(info)                                     # found by coverage although the memory holds one note
            self.assertIn("14 days", out[0]["content"])
            out2, info2 = hook.augment([{"role": "user", "content": "What is the capital of Australia and its population?"}])
            self.assertIsNone(info2)                                       # nothing like a perfect match: no notes
        finally:
            shutil.rmtree(d, ignore_errors=True)


class Tagged(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = MemoryStore(self.dir)
        self.hook = MemoryHook(self.store, min_cover=0.2)
        self.hook.record([{"role": "user", "content": "Project alpha database runs on port 5433 behind the proxy"}], "ok", tags=("alpha",))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def ask(self, tags):
        out, info = self.hook.augment([{"role": "user", "content": "Which port does the project database run on behind the proxy?"}], tags)
        return out, info

    def test_the_turn_is_logged_with_the_request_tags_and_only_that_tag_sees_it(self):
        self.assertEqual(self.store.list_notes(scope=None)["notes"][0]["tags"], ["alpha"])
        out, info = self.ask(("alpha",))
        self.assertIsNotNone(info)
        self.assertIn("5433", out[0]["content"])
        for other in ((), ("beta",)):
            out, info = self.ask(other)
            self.assertIsNone(info)                                  # another project, or no tag: the note is not seen
            self.assertNotIn("5433", out[0]["content"])

    def test_the_same_words_under_another_tag_are_another_conversation(self):
        self.assertNotEqual(MemoryHook.conv_key([{"role": "user", "content": "hello there"}], ("a",)),
                            MemoryHook.conv_key([{"role": "user", "content": "hello there"}], ("b",)))


if __name__ == "__main__":
    unittest.main()
