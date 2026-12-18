"""tools/memory/harness_template.py: the tool loop against its own fake server, and the pieces a harness author copies."""
import importlib.util
import json
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("harness_template", Path(__file__).resolve().parent.parent / "tools/memory/harness_template.py")
h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)


class Harness(unittest.TestCase):
    def test_selftest_passes(self):
        self.assertEqual(h.selftest(), 0)

    def test_the_tool_is_described_for_the_model(self):
        self.assertEqual(h.TOOL["function"]["name"], "search_memory")
        self.assertEqual(h.TOOL["function"]["parameters"]["required"], ["query"])
        self.assertIn("quotations", h.SYSTEM)

    def test_a_bad_tool_call_is_answered_not_raised(self):
        out = json.loads(h.run_tool("http://127.0.0.1:1", "k", {"function": {"name": "other", "arguments": "{}"}}))
        self.assertIn("error", out)
        out = json.loads(h.run_tool("http://127.0.0.1:1", "k", {"function": {"name": "search_memory", "arguments": "not json"}}))
        self.assertIn("error", out)


if __name__ == "__main__":
    unittest.main()
