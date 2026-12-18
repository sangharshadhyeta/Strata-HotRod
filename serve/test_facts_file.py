"""serve/facts_file.py: the engine's facts file, and the server's rewriting of it when the memory changes."""
import os
import shutil
import tempfile
import unittest

from serve import facts_file as ff


class FactsFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "facts.bin")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_round_trip_and_separator(self):
        facts = [[10, 11, 12, 13, 14], [20, 21, 22, 23]]
        self.assertTrue(ff.write(self.path, facts, 0, 999))
        got, sep = ff.read(self.path, 248320)
        self.assertEqual((got, sep), (facts, 999))

    def test_writing_the_same_facts_again_touches_nothing(self):
        facts = [[10, 11, 12, 13, 14]]
        self.assertTrue(ff.write(self.path, facts, 0, 999))
        t = os.stat(self.path).st_mtime_ns
        self.assertFalse(ff.write(self.path, facts, 0, 999))
        self.assertEqual(os.stat(self.path).st_mtime_ns, t)

    def test_short_facts_and_separator_tokens_are_dropped_and_long_ones_cut(self):
        self.assertTrue(ff.write(self.path, [[1, 2, 3], [5, 999, 6, 7, 8, 9], list(range(500))], 0, 999))
        got, _ = ff.read(self.path, 248320)
        self.assertEqual(got[0], [5, 6, 7, 8, 9])
        self.assertEqual(len(got[1]), ff.MAX_FACT_TOKENS)
        self.assertEqual(len(got), 2)

    def test_bad_files_are_refused(self):
        ff.write(self.path, [[10, 11, 12, 13, 14]], 0, 999)
        raw = open(self.path, "rb").read()
        open(self.path, "wb").write(raw[:-1])
        with self.assertRaises(ValueError):
            ff.read(self.path, 248320)
        bad = bytearray(raw); bad[30] ^= 1
        open(self.path, "wb").write(bytes(bad))
        with self.assertRaises(ValueError):
            ff.read(self.path, 248320)
        open(self.path, "wb").write(b"nonsense")
        with self.assertRaises(ValueError):
            ff.read(self.path, 248320)

    def test_engine_arguments(self):
        self.assertEqual(ff.facts_args({}), [])
        self.assertEqual(ff.facts_args({"memory_path": self.dir, "memory_facts": False}), [])
        self.assertEqual(ff.facts_args({"memory_path": self.dir}), ["--facts", self.path])
        self.assertEqual(ff.facts_args({"memory_path": self.dir, "memory_facts_bias": 2.5, "memory_facts_bias_min": 5}),
                         ["--facts", self.path, "--facts-bias", "2.5", "--facts-bias-min", "5"])
        self.assertEqual(ff.facts_args({"memory_path": self.dir, "memory_facts_bias": 0}), ["--facts", self.path])
        for bad in ({"memory_facts_bias": -1}, {"memory_facts_bias": 99}, {"memory_facts_bias": True}, {"memory_facts_bias_min": 2}):
            with self.assertRaises(ValueError):
                ff.facts_args({"memory_path": self.dir, **bad})


if __name__ == "__main__":
    unittest.main()
