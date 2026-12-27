"""The hand-off's state gate: with Loop Detection on, the first crossing waits for a second whole window."""
import tempfile
import unittest

from serve.state_gate import StateGate


def feed(gate, pattern):
    for i, changed in enumerate(pattern):
        gate._row({"req": 1, "ord": i, "layer": 0}, {"ids": [i if changed else -1]})


class RedoFirst(unittest.TestCase):
    def gate(self, redo):
        return StateGate(0.5, 4, tempfile.mkdtemp(), redo)

    def test_without_loop_detection_the_first_full_window_fires(self):
        g = self.gate(False)
        feed(g, [True] * 7)
        self.assertEqual(g.fired, 4)

    def test_with_it_a_second_window_must_stay_above(self):
        g = self.gate(True)
        feed(g, [True] * 7)
        self.assertEqual((g.redo_at, g.fired), (4, None))
        feed_from = [True] * 8
        g = self.gate(True)
        feed(g, feed_from + [True] * 3)
        self.assertEqual(g.fired, 8)

    def test_a_redo_that_works_ends_the_episode(self):
        g = self.gate(True)
        feed(g, [True] * 6 + [False] * 8)
        self.assertEqual((g.redo_at, g.fired), (None, None))


if __name__ == "__main__":
    unittest.main()
