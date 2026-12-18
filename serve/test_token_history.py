"""serve/test_token_history.py - the token history file from the Python side (the same bytes the engine reads and writes), the file name
derived from the prompt cache setting, and the backfill of saved sessions.

    python -m unittest serve.test_token_history
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest

from serve import token_history as th
from serve import runconfig


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def test_round_trip_and_a_torn_tail(self):
        p = os.path.join(self.d, "h")
        th.write_history(p, 248320, list(range(100, 160)))
        self.assertEqual(th.read_history(p, 248320), (list(range(100, 160)), ""))
        extra = th._record(list(range(500, 530)))
        with open(p, "ab") as f:
            f.write(extra)
        self.assertEqual(th.read_history(p, 248320)[0], list(range(100, 160)) + list(range(500, 530)))
        with open(p, "ab") as f:
            f.write(extra[:-5])                      # a record cut short
        toks, note = th.read_history(p, 248320)
        self.assertEqual(len(toks), 90)
        self.assertIn("half-written", note)

    def test_refusals(self):
        p = os.path.join(self.d, "h")
        th.write_history(p, 248320, [1, 2, 3])
        with self.assertRaises(ValueError):
            th.read_history(p, 151936)
        with open(os.path.join(self.d, "junk"), "wb") as f:
            f.write(b"not a history file at all")
        with self.assertRaises(ValueError):
            th.read_history(os.path.join(self.d, "junk"), 248320)

    def test_flipped_byte_drops_the_record(self):
        p = os.path.join(self.d, "h")
        th.write_history(p, 248320, list(range(10, 50)))
        b = bytearray(open(p, "rb").read())
        b[30] ^= 0x55
        open(p, "wb").write(bytes(b))
        toks, note = th.read_history(p, 248320)
        self.assertEqual(toks, [])
        self.assertIn("damaged", note)

    def test_first_version_file(self):
        toks = list(range(300, 340))
        n = len(toks)
        body = struct.pack(f"<{n}i", *toks)
        h = th.fnv(th.MAGIC1)
        h = th.fnv(struct.pack("<II", 1, 248320), h)
        h = th.fnv(struct.pack("<Q", n), h)
        blob = th.MAGIC1 + struct.pack("<II", 1, 248320) + struct.pack("<Q", n) + body + struct.pack("<Q", th.fnv(body, h))
        p = os.path.join(self.d, "v1")
        open(p, "wb").write(blob)
        self.assertEqual(th.read_history(p, 248320)[0], toks)

    def test_backfill_adds_each_session_once(self):
        cache = os.path.join(self.d, "cache")
        os.makedirs(cache)
        a, b = list(range(1000, 1100)), list(range(2000, 2060))
        for name, t in (("a", a), ("b", b), ("a_again", a + [])):
            json.dump({"fingerprint": "x", "tokens": t, "used": 0}, open(os.path.join(cache, name + ".json"), "w"))
        hist = os.path.join(self.d, "hist")
        th.write_history(hist, 248320, list(range(5, 25)))
        line = th.backfill(cache, hist, 248320)
        toks = th.read_history(hist, 248320)[0]
        self.assertEqual(toks, list(range(5, 25)) + a + b)
        self.assertIn("2 sessions", line)
        self.assertEqual(th.read_history(hist, 248320)[0], toks)
        th.backfill(cache, hist, 248320)             # a second run adds nothing
        self.assertEqual(th.read_history(hist, 248320)[0], toks)


class Names(unittest.TestCase):
    def test_either_setting_saves_tokens(self):
        self.assertEqual(th.history_path_for({"suffix_history": "/h/s.bin"}), "/h/s.bin")
        self.assertEqual(th.history_path_for({"prompt_cache_path": "/data/prompt-cache"}), "/data/prompt-cache.tokens")
        self.assertEqual(th.history_path_for({"prompt_cache_path": "/data/prompt-cache/"}), "/data/prompt-cache.tokens")
        self.assertEqual(th.history_path_for({"prompt_cache_path": "pc", "cwd": "/srv/x"}), "/srv/x/pc.tokens")
        self.assertIsNone(th.history_path_for({}))
        self.assertIsNone(th.history_path_for({"prompt_cache_path": "/data/pc", "token_history": False}))
        self.assertEqual(th.history_path_for({"prompt_cache_path": "/data/pc", "suffix_history": "/h/s.bin", "token_history": False}), "/h/s.bin")

    def test_the_engine_arguments(self):
        self.assertEqual(runconfig.suffix_history_args({"prompt_cache_path": "/data/pc"}), ["--suffix-history", "/data/pc.tokens"])
        self.assertEqual(runconfig.suffix_history_args({"suffix_history": "/h/s", "prompt_cache_path": "/data/pc"}), ["--suffix-history", "/h/s"])
        self.assertEqual(runconfig.suffix_history_args({"prompt_cache_path": "/data/pc", "suffix_history_tokens": 5000}),
                         ["--suffix-history", "/data/pc.tokens", "--suffix-history-tokens", "5000"])
        self.assertEqual(runconfig.suffix_history_args({}), [])


if __name__ == "__main__":
    unittest.main()
