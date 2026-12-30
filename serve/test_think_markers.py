"""serve/test_think_markers.py - the reasoning markers of a model's chat template: [THINK]/[/THINK] (Mistral/Tekken
v15, NemoChonk) against the plain-text  thinking/ pair, the parser's split, the template detection and the literal
masking of the markers inside a message.

    python -m unittest serve.test_think_markers
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate, OutputParser, literal_tags  # noqa: E402

THINK_JINJA = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}"
THINK_JINJA += "[INST]{{ messages[-1].content }}[/INST][THINK][/THINK]{% endif %}"


class Parser(unittest.TestCase):
    def test_bracket_markers_split_reasoning_and_content(self):
        p = OutputParser(thinking=True, think_start="[THINK]", think_end="[/THINK]")
        events = []
        for delta in ("[TH", "INK]let me think", " about it[/TH", "INK]\nThe answer is 4."):
            events += p.feed(delta)
        self.assertEqual([(e.kind, e.text) for e in events],
                         [("reasoning", "let me think"), ("reasoning", " about it"),
                          ("content", "The answer is 4.")])

    def test_a_leading_marker_is_dropped(self):
        p = OutputParser(thinking=True, think_start="[THINK]", think_end="[/THINK]")
        events = p.feed("[THINK]x[/THINK]y")
        self.assertEqual([(e.kind, e.text) for e in events], [("reasoning", "x"), ("content", "y")])

    def test_the_default_markers_are_unchanged(self):
        end = "<" + "/think>"
        p = OutputParser(thinking=True)
        events = p.feed("hmm" + end + "ok")
        self.assertEqual([(e.kind, e.text) for e in events], [("reasoning", "hmm"), ("content", "ok")])


class Template(unittest.TestCase):
    def test_the_markers_are_read_from_the_template(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8") as f:
            f.write(THINK_JINJA)
            path = f.name
        try:
            tpl = ChatTemplate(path)
            self.assertEqual((tpl.think_start, tpl.think_end), ("[THINK]", "[/THINK]"))
            own = ChatTemplate(ROOT / "serve/chat_template.jinja")
            self.assertEqual((own.think_start, own.think_end), ("", "</think>"))
        finally:
            os.unlink(path)

    def test_the_markers_are_masked_inside_a_message(self):
        tags = literal_tags((), extra=("[THINK]", "[/THINK]"))
        self.assertIn("[THINK]", tags)
        self.assertIn("[/THINK]", tags)
        self.assertEqual(len(set(tags.values())), len(tags))


if __name__ == "__main__":
    unittest.main()
