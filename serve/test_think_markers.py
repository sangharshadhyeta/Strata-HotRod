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
from serve.frontend import ChatTemplate, OutputParser, forced_call, literal_tags  # noqa: E402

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


class NemoChonkTemplate(unittest.TestCase):
    """The model's own chat template (serve/fixtures/nemochonk_chat_template.jinja, Tekken v15): [SYSTEM_PROMPT],
    [MODEL_SETTINGS], [THINK]/[/THINK], [TOOL_CALLS]name[ARGS]{json}, [TOOL_RESULTS]; tools in the OpenAI wrapper
    shape; reasoning_effort low/high/max with no way to turn thinking off."""

    @classmethod
    def setUpClass(cls):
        cls.tpl = ChatTemplate(ROOT / "serve/fixtures/nemochonk_chat_template.jinja",
                               {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})
        cls.user = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]
        cls.tools = [{"name": "get_weather", "description": "d",
                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]

    def test_render(self):
        self.assertEqual(self.tpl.call_style, "mistral")
        self.assertEqual(self.tpl.render(self.user),
                         '<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]'
                         '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]')
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather"',
                      self.tpl.render(self.user, tools=self.tools))
        self.assertIn('"reasoning_effort": "low"', self.tpl.render(self.user, reasoning_effort="low"))
        self.assertIn('"reasoning_effort": "max"', self.tpl.render(self.user, reasoning_effort="max"))

    def test_thinking_levels(self):
        self.assertEqual(self.tpl.efforts, {"low", "high", "max"})
        self.assertIs(self.tpl.thinking_off, False)
        self.assertEqual(self.tpl.client_levels(), ["low", "high", "max"])
        # a request for no thinking lands on the lowest level the template takes
        self.assertIn('"reasoning_effort": "low"', self.tpl.render(self.user, enable_thinking=False))

    def test_caps(self):
        self.assertTrue(self.tpl.caps["supports_tools"])
        self.assertTrue(self.tpl.caps["supports_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_parallel_tool_calls"])

    def test_tool_call_output(self):
        p = OutputParser(thinking=True, tools=self.tools, think_start=self.tpl.think_start,
                         think_end=self.tpl.think_end, call_start=self.tpl.call_start)
        events = []
        for delta in ("[THINK]hmm[/THINK]\nChecking.[TOOL_CALLS]get_weather[ARGS]",
                      '{"city": "Tehran"}', "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}"):
            events += p.feed(delta)
        events += p.finish()
        self.assertEqual([(e.kind, e.text if e.kind != "tool_call" else (e.call.name, e.call.arguments))
                          for e in events],
                         [("reasoning", "hmm"), ("content", "Checking."),
                          ("tool_call", ("get_weather", {"city": "Tehran"})),
                          ("tool_call", ("get_weather", {"city": "Rome"}))])

    def test_forced_call(self):
        self.assertEqual(forced_call({"type": "function", "function": {"name": "get_weather"}}, self.tools, "mistral"),
                         "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(forced_call({"type": "function", "function": {"name": "get_weather"}}, self.tools),
                         "<tool_call>\n<function=get_weather>\n")


if __name__ == "__main__":
    unittest.main()
