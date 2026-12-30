"""Tests for setup.py's Qwen4-35B-A3B GSQ-RCO family (the four RCO builds): the menu entry, the file names (shard 1, the
n-gram table as shard 2 under the shard's name), the sizes and bits per weight, the pack, draft-head and refusal settings.
Nothing is downloaded and no engine runs.

    python -m unittest tools.test_setup_qwen4
"""
from __future__ import annotations

import sys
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
        self.assertEqual(fams[-4:], ["nvfp4", "qwen4", "qwen36", "nemochonk"])

    def test_the_family_names_its_model_and_says_why_it_is_not_installable(self):
        self.assertEqual(FAM["title"], "Qwen4-35B-A3B")
        self.assertTrue(FAM["experimental"])
        self.assertIn("not pinned", FAM["unavailable"])
        self.assertIn("released engine", FAM["unavailable"])

    def test_the_family_is_refused_until_its_revision_is_pinned(self):
        # hf() needs a pinned commit (HF_REVISIONS); this family has none, so it has no URL of its own
        self.assertIsNone(FAM["hf"])
        self.assertIsNone(FAM["mmproj_hf"])
        for name, fam in setup.FAMILIES.items():
            if fam.get("unavailable"):
                self.assertIsNone(fam.get("hf"), name)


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

    def test_the_expert_profile_is_the_identity_order_file(self):
        self.assertEqual(FAM["profile"], "profile-empty.bin")


class Refusal(Base):
    """The install stops at the size step, before anything is downloaded or packed (the family is not pinned yet)."""

    def test_a_build_is_listed_then_refused_with_nothing_fetched(self):
        code, out, _ = self.main(["--family", "qwen4", "--model", "RCO-IQ3_XXS"], version="0.1.45", model=False,
                                 family=False)
        self.assertNotEqual(code, 0, out)
        self.assertIn("Qwen4-35B-A3B RCO-IQ3_XXS cannot be installed yet", out)
        self.assertEqual(self.downloads, [])
        self.assertEqual(self.runs, [])


if __name__ == "__main__":
    unittest.main()
