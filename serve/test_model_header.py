"""serve/test_model_header.py - the server reads the loaded model's top-k from its GGUF header (header only, read once per
file version): the rank range the route-resident switch offers is the model's top-k (<arch>.expert_used_count).  A config's
served name does not come from the file: default_model_name is unchanged.  A 10-pick model offers ranks 0..9.

    python -m unittest serve.test_model_header
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import runconfig
from serve.server import default_model_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_writer import GGUFWriter  # noqa: E402
import gguf_reader  # noqa: E402


def header(path, arch="qwen4exp", top_k=None, name=None):
    w = GGUFWriter()
    w.add("general.architecture", arch)
    if name is not None:
        w.add("general.name", name)
    w.add(f"{arch}.block_count", 48, "u32")
    w.add(f"{arch}.expert_count", 512, "u32")
    if top_k is not None:
        w.add(f"{arch}.expert_used_count", top_k, "u32")
    w.write(path)
    return path


def ranks_item(cfg):
    view = runconfig.view(cfg, "strata-test.json")
    return next(s for s in view["switches"] if s["key"] == "STRATA_ROUTE_RESIDENT_RANKS")


class ModelHeaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        runconfig._top_k_cache.clear()

    def tearDown(self):
        runconfig._top_k_cache.clear()
        self._tmp.cleanup()

    def cfg(self, model, **kw):
        base = {"exe": "strata", "args": ["--native", model, "--max-context", "32768"], "cwd": self.dir, "arch": "qwen4exp"}
        base.update(kw)
        return base

    def test_top_k_is_read_from_the_header(self):
        p8 = header(os.path.join(self.dir, "eight.gguf"), top_k=8)
        p10 = header(os.path.join(self.dir, "ten.gguf"), top_k=10)
        self.assertEqual(runconfig.model_top_k(self.cfg(p8)), 8)
        self.assertEqual(runconfig.model_top_k(self.cfg(p10)), 10)

    def test_a_relative_model_path_resolves_against_the_config_cwd(self):
        header(os.path.join(self.dir, "rel.gguf"), top_k=8)
        self.assertEqual(runconfig.model_top_k(self.cfg("rel.gguf")), 8)

    def test_the_rank_range_follows_the_model(self):
        p8 = header(os.path.join(self.dir, "eight.gguf"), top_k=8)
        p10 = header(os.path.join(self.dir, "ten.gguf"), top_k=10)
        self.assertEqual(ranks_item(self.cfg(p8))["rank_max"], 7)      # ranks 0..7: no ranks 8-9 on an 8-pick model
        self.assertEqual(ranks_item(self.cfg(p10))["rank_max"], 9)     # the 10-pick model: unchanged

    def test_no_readable_file_keeps_the_ten_pick_range(self):
        self.assertEqual(ranks_item({"exe": "strata", "args": ["--max-context", "32768"]})["rank_max"], 9)
        missing = self.cfg(os.path.join(self.dir, "missing.gguf"))
        self.assertIsNone(runconfig.model_top_k(missing))
        self.assertEqual(ranks_item(missing)["rank_max"], 9)

    def test_a_header_without_top_k_is_not_guessed(self):
        p = header(os.path.join(self.dir, "nok.gguf"), top_k=None)
        self.assertIsNone(runconfig.model_top_k(self.cfg(p)))

    def test_the_file_name_is_not_the_served_name(self):
        # an unnamed config of an existing model keeps its family name, even when the file carries general.name
        p = header(os.path.join(self.dir, "named.gguf"), top_k=8, name="Qwen3-Test-Eight")
        self.assertEqual(default_model_name(self.cfg(p)), "qwen3.8-flash-next")
        self.assertEqual(default_model_name(self.cfg(p, model_name="my-served-name")), "my-served-name")
        self.assertEqual(default_model_name(self.cfg(p, arch="qwen35moe")), "qwen3.6-35b-a3b")

    def test_no_file_keeps_the_family_name(self):
        self.assertEqual(default_model_name(self.cfg(os.path.join(self.dir, "none.gguf"))), "qwen3.8-flash-next")

    def test_the_header_is_not_re_read_on_every_view(self):
        p = header(os.path.join(self.dir, "once.gguf"), top_k=8)
        with mock.patch.object(gguf_reader, "GGUFFile", wraps=gguf_reader.GGUFFile) as opened:
            self.assertEqual(ranks_item(self.cfg(p))["rank_max"], 7)
            self.assertEqual(runconfig.model_top_k(self.cfg(p)), 8)
            self.assertEqual(ranks_item(self.cfg(p))["rank_max"], 7)
        self.assertEqual(opened.call_count, 1)

    def test_a_changed_file_is_read_again(self):
        p = header(os.path.join(self.dir, "chg.gguf"), top_k=8)
        with mock.patch.object(gguf_reader, "GGUFFile", wraps=gguf_reader.GGUFFile) as opened:
            self.assertEqual(runconfig.model_top_k(self.cfg(p)), 8)
            header(p, top_k=10)                                          # the same path, a new file version
            os.utime(p, ns=(1_000_000_000, 2_000_000_000))               # a new mtime, so the version changed
            self.assertEqual(runconfig.model_top_k(self.cfg(p)), 10)
        self.assertEqual(opened.call_count, 2)

    def test_an_unreadable_file_falls_back_and_is_not_re_opened(self):
        p = os.path.join(self.dir, "junk.gguf")
        with open(p, "wb") as f:
            f.write(b"not a gguf file at all")
        with mock.patch.object(gguf_reader, "GGUFFile", wraps=gguf_reader.GGUFFile) as opened:
            self.assertIsNone(runconfig.model_top_k(self.cfg(p)))
            self.assertEqual(ranks_item(self.cfg(p))["rank_max"], 9)     # the ten-pick fallback
            self.assertIsNone(runconfig.model_top_k(self.cfg(p)))
        self.assertEqual(opened.call_count, 1)


if __name__ == "__main__":
    unittest.main()
