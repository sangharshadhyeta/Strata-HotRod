"""Tests for setup.py's --no-mtp (issue 21): the MTP draft layer is optional.  With the flag, setup downloads and converts
no MTP tensors (tools/mtp_fetch.py, mtp_pack.py, mtp_rt.py, mtp_rt_any.py are never run), counts no MTP room in the disk
estimate, and writes a start line with --spec 2 (the native pack's required window), --suffix-draft 0 and no --mtp;
the Qwen3.6 family (its own engine path, --mtp N = a draft count) gets no --mtp.  Without the flag the same install
still prepares the draft layer, and a run again without the flag restores it.  Mocked - no downloads, no engine runs, nothing written outside a temp folder.

    python -m unittest tools.test_setup_nomtp
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import test_setup_golden as golden  # noqa: E402
import test_setup_qwen36 as q36  # noqa: E402
from test_setup_unsloth import Base  # the installer harness (mocked disk, network, GPU and engine)

M = "UD-IQ4_XS"          # a Flash-Next size with no image encoder (the shard path and the draft layer are the same)
MTP_TOOLS = {"mtp_fetch.py", "mtp_pack.py", "mtp_rt.py", "mtp_rt_any.py"}


def mtp_runs(runs):
    """The MTP preparation commands among the recorded runs (by the script they run)."""
    return [r for r in runs if len(r) > 1 and Path(r[1]).name in MTP_TOOLS]


def draft_args(args):
    return [x for x in args if x in ("--mtp", "--spec", "--spec-min-p")]


def need_gb(out):
    """The disk estimate of a 'not enough free disk space' refusal: the number after 'need ~'."""
    tail = out.split("need ~", 1)[1]
    return float(tail.split(" GB", 1)[0])


class NoMtpFlag(Base):
    """The Flash-Next install (the unsloth family, the same step 6 as the default family)."""

    def go(self, argv, **kw):
        """setup.main() on the Flash-Next size; engine 0.1.40 (UD-IQ4_XS needs 0.1.38 or newer)."""
        return self.main(argv, m=M, version="0.1.40", **kw)

    def drop_draft_layer(self):
        """The draft layer of an earlier run is not there: the case a fresh install starts from."""
        (self.t / "data" / "mtp" / "rt" / "experts.bin").unlink()

    def test_no_mtp_fetches_converts_and_builds_nothing(self):
        self.drop_draft_layer()
        code, out, cfg = self.go(["--no-mtp"])
        self.assertEqual(code, 0, out)
        self.assertEqual(mtp_runs(self.runs), [], self.runs)
        self.assertNotIn("only its ~5 GB", out)                 # the download line of a draft layer
        self.assertNotIn("MTP draft layer: ", out)              # its "ok" line
        self.assertIn("--no-mtp", out)

    def test_no_mtp_writes_a_start_line_without_drafts(self):
        self.drop_draft_layer()
        code, out, cfg = self.go(["--no-mtp"])
        self.assertEqual(code, 0, out)
        args = cfg["args"]
        self.assertEqual(draft_args(args), ["--spec"], args)    # the engine needs a verify window, not a draft layer
        self.assertEqual(args[args.index("--spec") + 1], "2")
        self.assertEqual(args[args.index("--suffix-draft") + 1], "0")
        self.assertIn("--native", args)                         # the model itself is still the start
        self.assertIn("--max-context", args)

    def test_no_mtp_downloads_only_the_model_files(self):
        self.drop_draft_layer()
        code, out, cfg = self.go(["--no-mtp"])
        self.assertEqual(code, 0, out)
        self.assertTrue(self.downloads)                          # the model's own shards are still downloaded
        self.assertFalse([u for u in self.downloads if "mtp" in u.lower()], self.downloads)

    def test_no_mtp_disk_estimate_counts_no_draft_room(self):
        # the estimate of a fresh install: 8 GB for the draft layer by default, nothing with --no-mtp
        self.drop_draft_layer()
        code, out_yes, _ = self.go([], free=0.0)
        self.assertNotEqual(code, 0)
        self.assertIn("need ~", out_yes)
        code, out_no, _ = self.go(["--no-mtp"], free=0.0)
        self.assertNotEqual(code, 0)
        self.assertIn("need ~", out_no)
        self.assertAlmostEqual(need_gb(out_yes) - need_gb(out_no), 8.0, delta=1.0, msg=(out_yes, out_no))

    def test_without_the_flag_the_draft_layer_is_prepared(self):
        self.drop_draft_layer()
        code, out, cfg = self.go([])
        self.assertEqual(code, 0, out)
        names = [Path(r[1]).name for r in mtp_runs(self.runs)]
        self.assertEqual(names, ["mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"], self.runs)
        args = cfg["args"]
        self.assertEqual(args[args.index("--spec") + 1], "4")
        self.assertIn("--mtp", args)

    def test_a_run_again_without_the_flag_restores_the_draft_layer(self):
        self.drop_draft_layer()
        code, out, cfg = self.go(["--no-mtp"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--mtp", cfg["args"])
        self.runs.clear()
        code, out, cfg = self.go([])                     # nothing was fetched by the flag run: fetch it now
        self.assertEqual(code, 0, out)
        self.assertEqual([Path(r[1]).name for r in mtp_runs(self.runs)],
                         ["mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"], self.runs)
        self.assertIn("--mtp", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "4")
        self.assertNotIn("--suffix-draft", cfg["args"])


class NativeIQNoMtp(unittest.TestCase):
    """Issue 33: the Qwen3.8 IQ3_S config satisfies the engine's native pack and serve startup requirements."""

    def test_iq3_s_cpu_vision_config(self):
        ram, cards = golden.PROFILES["64GB-1x32GB"]
        code, out, cfg, _ = golden.install(
            ram, cards, ["--setup", "--family", "qwen", "--model", "IQ3_S",
                         "--backend", "cuda", "--cuda", "13", "--context", "32768",
                         "--vision", "cpu", "--no-mtp", "--no-calibrate", "--no-start"])
        self.assertEqual(code, 0, out)
        args = cfg["args"]
        self.assertIn("--native", args)
        self.assertIn("--prefill", args)
        self.assertIn("--spec", args)
        self.assertEqual(args[args.index("--spec") + 1], "2")
        self.assertEqual(args[args.index("--suffix-draft") + 1], "0")
        self.assertNotIn("--mtp", args)
        self.assertNotIn("--spec-min-p", args)
        self.assertIn("--vision", args)
        self.assertFalse(cfg["vision"]["gpu"])


class Qwen36NoMtp(unittest.TestCase):
    """Qwen3.6 (its own engine path): the file carries its own MTP block; --mtp N is the draft count.  The harness is the
    one of test_setup_qwen36 (its tests are not run again here)."""
    setUp = q36.InstallOwnPath.setUp
    install = q36.InstallOwnPath.install

    def test_no_mtp_drops_the_draft_count(self):
        rc, out = self.install(model="UD-Q4_K_XL", vision="no", no_mtp=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(draft_args(self.cfg["args"]), [], self.cfg["args"])
        gets = [c for c in self.calls if c[0] == "get"]
        self.assertEqual(len(gets), 1)                          # the model file only: no draft download

    def test_without_the_flag_the_draft_count_stays(self):
        rc, out = self.install(model="UD-Q4_K_XL", vision="no")
        self.assertEqual(rc, 0, out)
        a = self.cfg["args"]
        self.assertEqual(a[a.index("--mtp") + 1], "2")


if __name__ == "__main__":
    unittest.main()
