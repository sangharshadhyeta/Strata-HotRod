import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kinds  # noqa: E402


class KindTests(unittest.TestCase):
    def test_default_is_auto_whatever_the_model(self):
        self.assertEqual(kinds.kind({}), "auto")
        self.assertEqual(kinds.kind({"Content-Type": "application/json"}), "auto")

    def test_header_wins_and_names_are_case_free(self):
        self.assertEqual(kinds.kind({"x-strata-mode": "qwen"}), "qwen")
        self.assertEqual(kinds.kind({"X-Strata-Mode": "donor"}), "donor")
        self.assertEqual(kinds.kind({"X-Strata-Mode": " auto "}), "auto")

    def test_invalid_header_raises(self):
        with self.assertRaises(kinds.KindError):
            kinds.kind({"X-Strata-Mode": "fast"})


if __name__ == "__main__":
    unittest.main()
