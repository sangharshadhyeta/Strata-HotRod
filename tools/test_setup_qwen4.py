"""Tests for setup.py's Qwen4-35B-A3B GSQ-RCO family (the four RCO builds): the menu, pinned GGUFs, profile format and complete mocked installer flow.
Nothing is downloaded and no engine runs.

    python -m unittest tools.test_setup_qwen4
"""
from __future__ import annotations

import sys
import json
import struct
import tempfile
from unittest import mock
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from test_setup_unsloth import Base  # the installer harness (mocked disk, network, GPU and engine)

FAM = setup.FAMILIES["qwen4"]
NGRAM_Q8_GB = 21.76
# the four builds: key, shard 1 in GB (the Hub's sizes), bits per weight
BUILDS = [("RCO-IQ2_S", 13.39, 2.75), ("RCO-Q2_K_XL", 14.46, 3.00), ("RCO-IQ3_XXS", 15.54, 3.25), ("RCO-IQ3_S", 16.61, 3.50)]


class Menu(unittest.TestCase):
    def test_the_family_is_listed_after_nvfp4_and_before_qwen36(self):
        fams = setup.menu_families(False) + list(setup.OWN_PATH_FAMILIES)
        self.assertEqual(fams[-3:], ["nvfp4", "qwen4", "qwen36"])

    def test_family_is_experimental_and_pinned(self):
        self.assertEqual(FAM["title"], "Qwen4-35B-A3B")
        self.assertTrue(FAM["experimental"])
        self.assertNotIn("unavailable", FAM)
        self.assertIn("/resolve/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/", FAM["hf"])
        self.assertEqual(FAM["hf"], FAM["mmproj_hf"])
        for size, digest in [*FAM["sha256"].values(), FAM["mmproj_sha256"]]:
            self.assertGreater(size, 0)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")


class Builds(unittest.TestCase):
    def names(self):
        return [m for m in setup.MODELS if "qwen4" in setup.MODELS[m].get("families", ())]

    def test_the_four_builds_are_the_qwen4_sizes(self):
        self.assertEqual(sorted(self.names()), sorted(k for k, _, _ in BUILDS))

    def test_the_shard_1_and_shard_2_names(self):
        for key, _, _ in BUILDS:
            build = key[len("RCO-"):]
            with self.subTest(build=key):
                self.assertEqual(setup.model_file(FAM, key, 1), f"Qwen4-35B-A3B-GSQ-RCO-{build}-00001-of-00002.gguf")
                # the n-gram table is shard 2 under the shard's own name (it carries its split keys)
                self.assertEqual(setup.model_file(FAM, key, 2), f"Qwen4-35B-A3B-GSQ-RCO-{build}-00002-of-00002.gguf")

    def test_the_n_gram_table_is_fetched_from_its_own_path(self):
        self.assertEqual(FAM["ngram"], "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        self.assertEqual(FAM["shards"], 2)
        self.assertEqual(setup.model_shards(FAM, "RCO-IQ3_XXS"), 2)

    def test_sizes_are_the_layers_plus_the_q8_table(self):
        for key, layers_gb, _ in BUILDS:
            with self.subTest(build=key):
                d = setup.MODELS[key]
                self.assertAlmostEqual(d["download_gb"], layers_gb + NGRAM_Q8_GB, delta=0.06)
                self.assertGreaterEqual(d["ram_gb"], d["download_gb"])   # the floor, as the download

    def test_bits_per_weight(self):
        for key, _, bpw in BUILDS:
            self.assertEqual(setup.MODELS[key]["bpw"], bpw, key)
            self.assertIn("bits per weight", setup.MODELS[key]["about"])

    def test_only_iq3_xxs_is_the_verified_build(self):
        self.assertEqual([k for k in self.names() if setup.MODELS[k].get("verified")], ["RCO-IQ3_XXS"])
        self.assertIn("78 of 80", setup.MODELS["RCO-IQ3_XXS"]["about"])


class Start(unittest.TestCase):
    def test_the_pack_is_made_with_compat_bf16(self):
        self.assertEqual(FAM["pack_args"], ["--compat-bf16"])

    def test_the_draft_head_is_the_files_own_block_40(self):
        self.assertEqual(FAM["mtp_layout"], "qwen4")
        self.assertTrue((ROOT / "tools" / "mtp_rt_any.py").is_file())

    def test_the_vision_encoder_is_the_bf16_projector(self):
        self.assertEqual(FAM["mmproj"], "mmproj-Qwen4-35B-A3B-BF16.gguf")
        self.assertTrue(FAM["vision"])

class Profile(unittest.TestCase):
    def test_generated_profile_matches_engine_format_and_is_reused(self):
        with tempfile.TemporaryDirectory() as t:
            pack = Path(t)
            shape = dict(layers=40, experts=256, top_k=8)
            path = setup.qwen4_profile(pack, shape)
            blob = path.read_bytes()
            self.assertEqual(struct.unpack_from("<4s5I", blob), (b"STRP", 1, 40, 256, 10240, 10240))
            self.assertEqual(len(blob), 24 + 8 * 10240)
            self.assertEqual(struct.unpack_from("<HH", blob, 24 + 4 * 40), (0, 1))
            self.assertEqual(struct.unpack_from("<i", blob, 24 + 4 * 10240 + 4)[0], 40)
            self.assertEqual(setup.qwen4_profile(pack, shape), path)
            self.assertEqual(path.read_bytes(), blob)
            path.write_bytes(b"STRP" + struct.pack("<5I", 1, 48, 512, 0, 0))
            with self.assertRaises(SystemExit):
                setup.qwen4_profile(pack, shape)


class Install(Base):
    def install(self, *args, version="0.1.45", model="RCO-IQ3_XXS", answers=None):
        shape = dict(layers=40, experts=256, top_k=8, total_experts=10240)
        # The existing harness mocks network, GPU, shell commands and GGUF I/O.
        with mock.patch.object(setup, "model_shape", return_value=shape), \
             mock.patch.object(setup, "build_engine", return_value=self.t / "engine"):
            rc, out, _ = self.main(["--family", "qwen4", "--model", model, *args],
                                   version=version, family=False, model=False, answers=answers)
        cfg = self.t / f"strata-qwen4-{model.lower()}.json"
        return rc, out, json.loads(cfg.read_text()) if cfg.exists() else None

    def test_download_pack_profile_and_embedded_mtp(self):
        rc, out, cfg = self.install("--vision", "no")
        self.assertEqual(rc, 0, out)
        first = setup.model_file(FAM, "RCO-IQ3_XXS", 1)
        second = setup.model_file(FAM, "RCO-IQ3_XXS", 2)
        self.assertEqual(self.downloads, [FAM["hf"] + first, FAM["hf"] + FAM["ngram"]])
        self.assertEqual(self.verified, [(first, *FAM["sha256"][first]), (second, *FAM["sha256"][FAM["ngram"]])])
        packs = [r for r in self.runs if "iq_pack.py" in r[1]]
        self.assertEqual(len(packs), 1)
        self.assertIn("--compat-bf16", packs[0])
        self.assertNotIn("--hc-q8", packs[0])
        mtp = [r for r in self.runs if "mtp_rt_any.py" in r[1]]
        self.assertEqual(len(mtp), 1)
        self.assertIn("qwen4", mtp[0])
        self.assertFalse(any("mtp_fetch.py" in r[1] for r in self.runs))
        a = cfg["args"]
        self.assertTrue(setup.flag_value(a, "--ple-gguf").endswith(second))
        self.assertEqual(setup.flag_value(a, "--spec"), "4")
        self.assertTrue(Path(setup.flag_value(a, "--expert-profile")).is_file())
        self.assertIn("mtp-qwen4-rco-iq3_xxs", setup.flag_value(a, "--mtp"))
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-rco-iq3_xxs")

    def test_no_mtp(self):
        rc, out, cfg = self.install("--vision", "no", "--no-mtp")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("--mtp", cfg["args"])
        self.assertEqual(setup.flag_value(cfg["args"], "--spec"), "2")
        self.assertEqual(setup.flag_value(cfg["args"], "--suffix-draft"), "0")
        self.assertFalse(any("mtp_rt_any.py" in r[1] for r in self.runs))

    def test_interactive_enter_enables_embedded_mtp(self):
        rc, out, cfg = self.install("--vision", "no", "--context", "32768", "--kv", "int8", answers={})
        self.assertEqual(rc, 0, out)
        self.assertTrue(any("Enable embedded MTP" in prompt and "[y]" in prompt for prompt in self.asked))
        self.assertIn("--mtp", cfg["args"])
        self.assertIn("no separate MTP weights are downloaded", out)
        self.assertTrue(any("mtp_rt_any.py" in r[1] for r in self.runs))
        self.assertFalse(any("mtp_fetch.py" in r[1] for r in self.runs))
        self.assertEqual(len(self.downloads), 2)

    def test_interactive_no_skips_conversion(self):
        rc, out, cfg = self.install("--vision", "no", "--context", "32768", "--kv", "int8",
                                    answers={"Enable embedded MTP": "n"})
        self.assertEqual(rc, 0, out)
        self.assertTrue(any("Enable embedded MTP" in prompt for prompt in self.asked))
        self.assertNotIn("--mtp", cfg["args"])
        self.assertEqual(setup.flag_value(cfg["args"], "--spec"), "2")
        self.assertFalse(any("mtp_rt_any.py" in r[1] or "mtp_fetch.py" in r[1] for r in self.runs))
        self.assertEqual(len(self.downloads), 2)

    def test_explicit_no_mtp_does_not_ask(self):
        rc, out, cfg = self.install("--vision", "no", "--context", "32768", "--kv", "int8", "--no-mtp",
                                    answers={})
        self.assertEqual(rc, 0, out)
        self.assertFalse(any("Enable embedded MTP" in prompt for prompt in self.asked))
        self.assertNotIn("--mtp", cfg["args"])

    def test_existing_embedded_runtime_is_reused(self):
        rt = self.t / "data" / "mtp-qwen4-rco-iq3_xxs" / "rt"
        rt.mkdir(parents=True)
        for name in ("experts.bin", "experts.txt", "dense.bin", "dense.txt"):
            (rt / name).write_bytes(b"test")
        rc, out, cfg = self.install("--vision", "no")
        self.assertEqual(rc, 0, out)
        self.assertEqual(setup.flag_value(cfg["args"], "--mtp"), str(rt))
        self.assertIn("already converted embedded MTP", out)
        self.assertFalse(any("mtp_rt_any.py" in r[1] or "mtp_fetch.py" in r[1] for r in self.runs))

    def test_incomplete_embedded_runtime_is_reconverted(self):
        rt = self.t / "data" / "mtp-qwen4-rco-iq3_xxs" / "rt"
        rt.mkdir(parents=True)
        (rt / "experts.bin").write_bytes(b"partial")
        rc, out, cfg = self.install("--vision", "no")
        self.assertEqual(rc, 0, out)
        self.assertIn("--mtp", cfg["args"])
        self.assertTrue(any("mtp_rt_any.py" in r[1] for r in self.runs))
        self.assertFalse(any("mtp_fetch.py" in r[1] for r in self.runs))

    def test_old_engine_refused_before_download(self):
        rc, out, _ = self.install(version="0.1.44")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("0.1.45", out)
        self.assertEqual(self.downloads, [])

    def test_cpu_vision_uses_pinned_projector(self):
        rc, out, cfg = self.install("--vision", "cpu", "--no-mtp")
        self.assertEqual(rc, 0, out)
        self.assertIn(FAM["mmproj_hf"] + FAM["mmproj"], self.downloads)
        self.assertIn((FAM["mmproj"], *FAM["mmproj_sha256"]), self.verified)
        self.assertFalse(cfg["vision"]["gpu"])
        self.assertTrue(cfg["vision"]["mmproj"].endswith(FAM["mmproj"]))

    def test_local_files_with_published_ngram_name(self):
        folder = self.t / "local"
        (folder / "ngram").mkdir(parents=True)
        first = folder / setup.model_file(FAM, "RCO-IQ3_XXS", 1)
        first.touch()
        table = folder / FAM["ngram"]
        table.touch()
        with mock.patch.object(setup, "whole_shard", return_value=True):
            rc, out, cfg = self.install("--gguf-dir", str(folder), "--no-mtp", "--vision", "no")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.downloads, [])
        second = folder / setup.model_file(FAM, "RCO-IQ3_XXS", 2)
        self.assertTrue(second.samefile(table))
        self.assertEqual(setup.flag_value(cfg["args"], "--native"), str(first))

    def test_existing_shard_names_are_recognized(self):
        folder = self.t / "ggufs"
        folder.mkdir()
        first = folder / setup.model_file(FAM, "RCO-Q2_K_XL", 1)
        first.touch()
        self.assertIsNone(setup.gguf_dir_problem(folder, first, FAM, "RCO-Q2_K_XL"))

    def test_update_does_not_import_flash_next_draft_vocab(self):
        with mock.patch.object(setup, "refresh_draft_vocab") as refresh:
            setup.refresh_shared_draft_vocab({"model_name": "qwen4-35b-a3b-rco-iq3_xxs",
                                             "args": ["--mtp", "/tmp/mtp-qwen4/rt"]}, set())
            refresh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
