"""Tests for setup.py's NemoChonk-Nano-95B-A7B family (OWN_PATH_FAMILIES, arch nemochonk): the pinned and hashed
files, the menu entry, the family flags (no vision, no parallel, no MTP draft) and the config install_own_path writes.

    python -m unittest tools.test_setup_nemochonk
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

REPO = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"


def args(**kw):
    base = dict(family="nemochonk", model=None, check=False, yes=True, vision=None, models_dir=None, gguf_dir=None,
                context=None, rope_scaling=None, rope_scale=None, kv=None, resident_budget_gib=None, low_ram="auto",
                vram_reserve_mib=None, host=None, api_key=None, browser=None, no_start=True, data_dir=None, gpu=None,
                no_mtp=False, parallel=None)
    base.update(kw)
    return argparse.Namespace(**base)


def run(fn, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            return fn(*a, **kw), out.getvalue()
        except SystemExit as e:
            return e.code, out.getvalue()


class NemochonkEntries(unittest.TestCase):
    def test_pinned_and_hashed(self):
        fam = setup.OWN_PATH_FAMILIES["nemochonk"]
        self.assertEqual(setup.HF_REVISIONS[REPO], "e91443894077fb5c48c426c242fe05e277bf9137")
        self.assertIn(REPO, fam["hf"])
        self.assertRegex(fam["hf"], r"/resolve/[0-9a-f]{40}/")
        self.assertEqual(fam["arch"], "nemochonk")
        self.assertEqual(fam["name"], "nemochonk-nano-95b-a7b")
        self.assertEqual(list(fam["models"]), ["IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS"])
        for m in fam["models"]:
            size, sha = fam["sha256"][fam["file"].format(q=m)]
            self.assertGreater(size, 20e9)
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertEqual(fam["sha256"]["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"][0], 39965122144)
        self.assertEqual(fam["kv_bytes_per_token"], 8 * (2 * 256 + 128) * 4)
        self.assertIs(fam["vision"], False)
        self.assertIs(fam["parallel"], False)
        self.assertEqual(fam["mtp"], 0)

    def test_not_a_pack_family(self):
        self.assertNotIn("nemochonk", setup.FAMILIES)
        for m, d in setup.MODELS.items():
            self.assertNotIn("nemochonk", d.get("families", ()))

    def test_vision_and_parallel_are_off(self):
        fam = setup.OWN_PATH_FAMILIES["nemochonk"]
        gpu = {"index": 0, "count": 1, "vram_gb": 8.0, "name": "Test GPU"}
        self.assertEqual(setup.own_path_vision(args(vision="yes"), fam, gpu, False), "none")
        self.assertEqual(setup.own_path_parallel_recommend(fam, "IQ3_S", 8.0, 8192), 0)
        note = setup.own_path_parallel_note(None, fam, "IQ3_S", 8.0, 8192)
        self.assertIn("not supported", note[0])


class Install(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.calls = []
        self.cfg = {}
        eng = self.root / "engine"

        def engine_step(a, gpu, hip, amd, cuda_tk, vision):
            return self.root / "llama", eng, {"version": "0.1.44"}, [], gpu, vision

        def write_cfg(path, cfg, source=None):
            self.cfg = cfg
            self.calls.append(("config", path.name))

        patches = [mock.patch.object(setup, "download", lambda url, dst, what=None: self.calls.append(("get", url))),
                   mock.patch.object(setup, "verify_sha256", lambda s, size, sha, own=False: None),
                   mock.patch.object(setup, "free_gb", lambda p: 500.0),
                   mock.patch.object(setup, "pip_install", lambda *a, **k: None),
                   mock.patch.object(setup, "engine_step", engine_step),
                   mock.patch.object(setup, "engine_families", lambda e: {"qwen4exp", "qwen35moe", "nemochonk"}),
                   mock.patch.object(setup, "run", lambda cmd, **k: self.calls.append(("run", cmd))),
                   mock.patch.object(setup, "data_folder", lambda d: (self.root / "data", [])),
                   mock.patch.object(setup, "write_setup_config", write_cfg),
                   mock.patch.object(setup, "write_run_script", lambda tag, p, port, o=True: self.root / f"run-{tag}.sh"),
                   mock.patch.object(setup, "recommend_pool_workers", lambda a: a),
                   mock.patch.object(setup, "ROOT", self.root)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_installs_iq3_s_and_writes_the_config(self):
        gpu = {"index": 0, "count": 1, "vram_gb": 8.0, "name": "Test GPU"}
        rc, out = run(setup.install_own_path, args(models_dir=str(self.root / "models"), model="IQ3_S", context=8192),
                      "nemochonk", gpu, False, [], 13, [], 8080, 64.0, None)
        self.assertEqual(rc, 0, out)
        get = [c for c in self.calls if c[0] == "get"]
        self.assertEqual(len(get), 1)
        self.assertIn("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf", get[0][1])
        self.assertEqual(self.cfg["arch"], "nemochonk")
        self.assertEqual(self.cfg["model_name"], "nemochonk-nano-95b-a7b-iq3_s")
        self.assertIn("--native", self.cfg["args"])
        a = self.cfg["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertEqual(a[a.index("--expert-cache") + 1], "auto")
        self.assertNotIn("--mtp", self.cfg["args"])
        self.assertNotIn("--vision", self.cfg["args"])
        self.assertNotIn("parallel", self.cfg)
        self.assertNotIn("vision", self.cfg)
        # the tokenizer (and the model's chat template) come from the GGUF through tools/strata_tokenizer.py
        tok = [c for c in self.calls if c[0] == "run" and "strata_tokenizer.py" in " ".join(c[1])]
        self.assertEqual(len(tok), 1)

    def test_migrates_legacy_launcher_to_existing_shared_engine(self):
        eng = self.root / "engine"
        eng.mkdir()
        (eng / setup.EXE).touch()
        old = self.root / "build-hotrod-nano" / setup.EXE
        cfg = {"arch": "nemochonk", "exe": str(old), "args": ["--native", "model.gguf"]}
        card = {"arch": 89, "index": 0}
        with mock.patch.object(setup, "engine_runs_on", return_value=True), \
             mock.patch.object(setup, "write_config") as write, \
             mock.patch.object(setup, "build_engine") as build:
            result = setup.ensure_engine_for([card], self.root / "nano.json", cfg, True)
        self.assertEqual(result["exe"], str(eng / setup.EXE))
        build.assert_not_called()
        write.assert_called_once()

    def test_kv_is_written_for_the_family(self):
        gpu = {"index": 0, "count": 1, "vram_gb": 8.0, "name": "Test GPU"}
        rc, out = run(setup.install_own_path,
                      args(models_dir=str(self.root / "models"), model="IQ3_S", context=8192, kv="int8", vram_reserve_mib=600),
                      "nemochonk", gpu, False, [], 13, [], 8080, 64.0, None)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("does not use them", out)
        a = self.cfg["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertEqual(a[a.index("--vram-reserve-mib") + 1], "600")
        self.assertNotIn("--expert-vram", a)


if __name__ == "__main__":
    unittest.main()
