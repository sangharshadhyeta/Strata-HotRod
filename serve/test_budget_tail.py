"""S15 (ported from Qwen main, b6f73c09a): the thinking budget's wrap-up keeps the tokens the engine emitted after STOP.

The budget's cut can fall inside a verify window: the engine finishes the window before it sees the STOP and holds those
tokens.  The engine's drain keeps them (StrataEngine.tail_ids) and the budget path takes them into the pass before the
wrap-up, so the next pass's prompt is the engine's own sequence.  No GPU, no server: the engine's line queue is faked, and
the budget path runs through Service._run with a fake engine.  STRATA_BUDGET_TAIL=0 drops them (the old behaviour).
"""
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


class DrainTest(unittest.TestCase):
    """StrataEngine.generate: the tokens read after STOP, while the consumer's close drains to DONE."""

    def _engine(self, lines, can_stop=True):
        eng = object.__new__(server.StrataEngine)
        eng.lines = queue.Queue()
        for line in lines:
            eng.lines.put(line)
        eng.sent = []
        eng._write_line = eng.sent.append
        eng.alive = lambda: True
        eng.can_stop = can_stop
        eng.silence_s = 0
        eng.progress, eng.progress_ms, eng.reused = None, 0, 0
        eng.prefill_tok_s_mean = None
        eng.last = {}
        eng._parse_done = lambda line: None
        return eng

    def test_tokens_read_after_stop_are_kept(self):
        eng = self._engine(["T 1", "T 2", "T 3", "T 4", "DONE 0"])
        gen = eng.generate([5, 6], 100, {}, threading.Event())
        self.assertEqual(next(gen), 1)
        gen.close()                                   # the consumer stops: STOP, then the drain to DONE
        self.assertEqual(eng.sent, ["GEN 100 5,6", "STOP"])
        self.assertEqual(eng.tail_ids, [2, 3, 4])

    def test_a_new_request_starts_with_an_empty_tail(self):
        eng = self._engine(["T 1", "T 2", "DONE 0"])
        gen = eng.generate([5], 100, {}, threading.Event())
        next(gen)
        gen.close()
        self.assertEqual(eng.tail_ids, [2])
        eng.lines.put("T 9")
        eng.lines.put("DONE 0")
        for _ in eng.generate([5], 100, {}, threading.Event()):
            pass
        self.assertEqual(eng.tail_ids, [])            # reset at the start of each request

    def test_an_engine_that_cannot_stop_keeps_no_tail(self):
        # an engine without STOP runs on to its DONE: those tokens are not a window's tail and are not kept
        eng = self._engine(["T 1", "T 2", "DONE 0"], can_stop=False)
        gen = eng.generate([5], 100, {}, threading.Event())
        next(gen)
        gen.close()
        self.assertEqual(eng.sent, ["GEN 100 5"])
        self.assertEqual(eng.tail_ids, [])


class SpliceEngine(server.MockEngine):
    """Pass one: the scripted thinking, then (when the consumer stops it) the window's tail is what the engine holds.
    Pass two: the answer.  Every prompt it is sent is kept."""

    def __init__(self, tok, first, tail, answer):
        super().__init__(tok, first)
        self.scripts = [tok.encode(first, parse_special=True), tok.encode(answer, parse_special=True) + tok.encode(
            server.IM_END, parse_special=True)]
        self.tail = tok.encode(tail, parse_special=True)
        self.prompts, self.tail_ids = [], []

    def alive(self):
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        first_pass = len(self.prompts) == 1
        self.tail_ids = []
        script = self.scripts[0 if first_pass else 1]
        try:
            for t in script[:max_new]:
                yield t
        finally:
            if first_pass:                            # the engine saw the STOP after its window: the tail is held
                self.tail_ids = list(self.tail)
        self.last = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0, "finish": "stop"}


class SpliceTest(unittest.TestCase):
    def _run(self, tail):
        tok = server.ByteTokenizer()
        engine = SpliceEngine(tok, "abcdefghijklmnop", tail, "Answer.")
        svc = server.Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        ids = tok.encode("Say hi.", parse_special=True)
        events = list(svc._run(ids, True, None, 400, {"reasoning_budget_tokens": 5}, threading.Event()))
        return engine, events

    # the budget is 5 thinking tokens: the first pass's text (the prompt's end) is the 5 scripted tokens, then the tail
    BUDGET = 5

    def test_the_tail_is_in_the_next_pass_before_the_wrap_up(self):
        tok = server.ByteTokenizer()
        engine, _ = self._run(tail="XY")
        self.assertEqual(len(engine.prompts), 2, "the thinking was wrapped up, then answered")
        first, second = engine.prompts
        seg = tok.encode("abcdefghijklmnop", parse_special=True)[:self.BUDGET]
        tail = list(engine.tail)
        at = len(first) + self.BUDGET
        # the second pass's prompt is the engine's own sequence: the prompt, what it generated, the tail, then the wrap-up
        self.assertEqual(second[len(first):at], seg)
        self.assertEqual(second[at:at + len(tail)], tail)
        wrap = tok.encode(server.REASONING_WRAP_UP, parse_special=True)
        self.assertEqual(second[at + len(tail):at + len(tail) + len(wrap)], wrap)

    def test_the_tail_is_dropped_when_switched_off(self):
        tok = server.ByteTokenizer()
        with mock.patch.object(server, "BUDGET_TAIL", False):
            engine, _ = self._run(tail="XY")
        first, second = engine.prompts
        wrap = tok.encode(server.REASONING_WRAP_UP, parse_special=True)
        at = len(first) + self.BUDGET
        self.assertEqual(second[at:at + len(wrap)], wrap)   # the wrap-up follows the cut at once, as before

    def test_a_tail_that_ends_the_thinking_skips_the_wrap_up(self):
        tok = server.ByteTokenizer()
        engine, _ = self._run(tail="</think>")
        first, second = engine.prompts
        tail = list(engine.tail)
        wrap = tok.encode(server.REASONING_WRAP_UP, parse_special=True)
        at = len(first) + self.BUDGET
        self.assertEqual(second[at:at + len(tail)], tail)
        self.assertNotEqual(second[at + len(tail):at + len(tail) + len(wrap)], wrap)


if __name__ == "__main__":
    unittest.main()
