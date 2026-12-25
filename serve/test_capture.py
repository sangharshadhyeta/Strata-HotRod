"""serve/test_capture.py - the capture record (docs/SPEC-capture.md, sections A and B, the ring, the reader, the engine hook).

Fakes and temporary folders only.  Run with the other suites:
    PYTHONPATH=serve python -m unittest serve.test_capture
"""
import array
import contextlib
import json
import os
import shutil
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import capture as cap
from serve import capture_read
from serve.capture_format import encode_header, encode_record, is_segment_name
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
TURN = 7                                   # a stand-in turn token (the real one is StrataEngine.TURN_ID)
CONV_A = [TURN, 1, 2, TURN, 3, 4, TURN, 5]  # system, user, assistant: the conversation key is these eight ids
CONV_B = [TURN, 9, 9, TURN, 8, 8, TURN, 6]  # another conversation


def ids(xs):
    return array.array("i", xs).tobytes()


class TempFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="capture-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.dir = os.path.join(self.tmp, "capture")


class RoundTrip(TempFolder):
    def test_a_b_and_engine_kinds_round_trip(self):
        c = cap.Capture(self.dir, "fp-1", model="m1", turn_id=TURN)
        self.assertTrue(c.request(CONV_A + [40, 41], [50, 51, 52], "stop", {"reasoning_tokens": 2, "completion_tokens": 3}))
        self.assertTrue(c.add_preference("req-x", True))
        self.assertTrue(c.add_engine_record("C", {"layer": 4, "count": 3},
                                            {"sum": ("f4", array.array("f", [1.5, -2.0])), "pos": ("i4", array.array("i", [7]))}))
        self.assertTrue(c.add_engine_record("D", {"token": 12}, {"top_ids": ("i4", array.array("i", [1, 2, 3]))}))
        self.assertTrue(c.add_engine_record("E", {"expert": 5}, {"y": ("f2", bytes(8))}))
        c.close()
        recs = list(capture_read.iter_records(self.dir))
        kinds = [r["kind"] for r in recs]
        self.assertEqual(kinds, ["A", "B", "C", "D", "E"])
        a = recs[0]
        self.assertEqual(a["meta"]["finish"], "stop")
        self.assertEqual(a["meta"]["completion_tokens"], 3)
        self.assertEqual(a["meta"]["conv_len"], 7)          # up to and including the third turn token (index 6)
        self.assertEqual(a["arrays"]["prompt"].tolist(), CONV_A + [40, 41])
        self.assertEqual(a["arrays"]["answer"].tolist(), [50, 51, 52])
        self.assertEqual(recs[1]["meta"], {"type": "explicit", "req": "req-x", "chosen": True, "t": recs[1]["meta"]["t"]})
        self.assertEqual(recs[2]["meta"]["layer"], 4)
        self.assertEqual(recs[2]["arrays"]["sum"].tolist(), [1.5, -2.0])
        self.assertEqual(recs[3]["arrays"]["top_ids"].tolist(), [1, 2, 3])
        self.assertEqual(recs[4]["arrays"]["y"], bytes(8))

    def test_header_and_owner_only_modes(self):
        c = cap.Capture(self.dir, "fp-9", model="m9", turn_id=TURN)
        c.request(CONV_A, [1], "stop", {})
        c.close()
        paths = capture_read.segment_paths(self.dir)
        self.assertEqual(len(paths), 1)
        h = capture_read.read_segment_header(paths[0])
        self.assertEqual((h["format"], h["fingerprint"], h["model"], h["seq"]), (1, "fp-9", "m9", 1))
        self.assertEqual(os.stat(self.dir).st_mode & 0o777, 0o700)
        self.assertEqual(os.stat(paths[0]).st_mode & 0o777, 0o600)

    def test_fingerprint_filter_and_bad_header(self):
        c = cap.Capture(self.dir, "fp-A", turn_id=TURN)
        c.request(CONV_A, [1], "stop", {})
        c.close()
        self.assertEqual(len(list(capture_read.iter_records(self.dir, fingerprint="fp-A"))), 1)
        self.assertEqual(list(capture_read.iter_records(self.dir, fingerprint="other")), [])
        with open(os.path.join(self.dir, "seg-00000099.cap"), "wb") as f:
            f.write(b"NOTCAPTURE" + bytes(40))
        with self.assertRaises(ValueError):
            list(capture_read.iter_records(self.dir))
        self.assertEqual(len(list(capture_read.iter_records(self.dir, skip_bad=True))), 1)

    def test_torn_tail_is_not_read(self):
        os.makedirs(self.dir)
        path = os.path.join(self.dir, "seg-00000001.cap")
        with open(path, "wb") as f:
            f.write(encode_header("fp", "m", 1, time.time()))
            f.write(encode_record("B", {"type": "explicit", "req": "one", "chosen": True}))
            f.write(encode_record("B", {"type": "explicit", "req": "two", "chosen": False})[:-5])
        got = [r["meta"]["req"] for r in capture_read.iter_records(self.dir)]
        self.assertEqual(got, ["one"])

    def test_engine_hook_refuses_other_kinds(self):
        c = cap.Capture(self.dir, "fp", start=False)
        with self.assertRaises(ValueError):
            c.add_engine_record("A", {}, {})
        c.close()


# A D record packed by the engine's C++ packer (include/strata/capture/record_pack.hpp), from tools/capture/capture_pack_test.cpp:
# req "e1-2", t 1000.5, ord 64, layer 3, reply 1 (the per-reply id), ids 511 - 3i, logits 0.5i - 3 (i = 0..31).  Pinned here so
# the reader is checked against the engine's bytes, not against this file's own encoder.
GOLDEN_D_HEX = (
    "6b010000343e78fc04660000007b22726571223a2265312d32222c2274223a313030302e3530302c226f7264223a36342c226c61796572223a332c22726570"
    "6c79223a312c22617272617973223a5b5b22696473222c226934222c33325d2c5b226c6f67697473222c226634222c33325d5d7dff010000fc010000f9010000f60100"
    "00f3010000f0010000ed010000ea010000e7010000e4010000e1010000de010000db010000d8010000d5010000d2010000cf010000cc010000c9010000c6010000"
    "c3010000c0010000bd010000ba010000b7010000b4010000b1010000ae010000ab010000a8010000a5010000a2010000000040c0000020c0000000c00000c0bf000080"
    "bf000000bf000000000000003f0000803f0000c03f0000004000002040000040400000604000008040000090400000a0400000b0400000c0400000d0400000e0"
    "400000f04000000041000008410000104100001841000020410000284100003041000038410000404100004841")


class EngineRouterRecords(TempFolder):
    """The engine's D records (SPEC-capture section D) as the reader sees them, and the engine's files in the shared ring."""

    def test_golden_d_record_from_the_engine_packer_reads_back(self):
        os.makedirs(self.dir)
        path = os.path.join(self.dir, "eng-00000001-00000001.cap")
        with open(path, "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(bytes.fromhex(GOLDEN_D_HEX))
        recs = list(capture_read.iter_records(self.dir, kinds={"D"}, fingerprint="fp-eng"))
        self.assertEqual(len(recs), 1)
        meta = recs[0]["meta"]
        self.assertEqual((meta["req"], meta["t"], meta["ord"], meta["layer"], meta["reply"]), ("e1-2", 1000.5, 64, 3, 1))
        self.assertEqual(recs[0]["arrays"]["ids"].tolist(), [511 - 3 * i for i in range(32)])
        self.assertEqual(recs[0]["arrays"]["logits"].tolist(), [0.5 * i - 3.0 for i in range(32)])

    def test_wide_tail_d_record_reads_back(self):
        # STRATA_CAPTURE_TAIL=64 (LOOP-SIGNAL-2 §5.4): the same record shape with 64 ids and logits, and the reply id
        meta = {"req": "e1-2", "t": 1003.5, "ord": 256, "layer": 3, "reply": 4}
        ids = array.array("i", [511 - 3 * i for i in range(64)])
        logits = array.array("f", [0.5 * i - 3.0 for i in range(64)])
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "eng-00000001-00000001.cap"), "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(encode_record("D", meta, {"ids": ("i4", ids), "logits": ("f4", logits)}))
        recs = list(capture_read.iter_records(self.dir, kinds={"D"}, fingerprint="fp-eng"))
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["meta"]["reply"], 4)
        self.assertEqual(recs[0]["arrays"]["ids"].tolist(), [511 - 3 * i for i in range(64)])
        self.assertEqual(recs[0]["arrays"]["logits"].tolist(), [0.5 * i - 3.0 for i in range(64)])

    def test_an_old_d_record_without_reply_still_reads(self):
        # backward compatibility: a record written before the reply id existed lacks the field; the reader tolerates it
        meta = {"req": "e1-2", "t": 1000.5, "ord": 64, "layer": 3}
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "eng-00000001-00000001.cap"), "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(encode_record("D", meta, {"ids": ("i4", array.array("i", range(32))),
                                              "logits": ("f4", array.array("f", range(32)))}))
        recs = list(capture_read.iter_records(self.dir, kinds={"D"}, fingerprint="fp-eng"))
        self.assertEqual(len(recs), 1)
        self.assertIsNone(recs[0]["meta"].get("reply"))
        self.assertEqual(len(recs[0]["arrays"]["ids"]), 32)

    def test_d_record_with_drafter_state_and_change_rate_reads_back(self):
        # step 2 (LOOP-SIGNAL-2 §5.2/§3): the extensible meta - the per-window drafter state (the autopilot signal, with the
        # window's timestamp) and the on-device top-1 change-rate reduction - ride the D record and join it to its reply
        meta = {"req": "e1-2", "t": 1004.5, "ord": 512, "layer": 3, "reply": 5,
                "spec_ta": 12, "spec_to": 15, "spec_wa": 3, "spec_wo": 4, "spec_t": 1004.25, "spec_c": 0.875, "chg": [7, 12]}
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "eng-00000001-00000001.cap"), "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(encode_record("D", meta, {"ids": ("i4", array.array("i", [511 - 3 * i for i in range(32)])),
                                              "logits": ("f4", array.array("f", [0.5 * i - 3.0 for i in range(32)]))}))
        recs = list(capture_read.iter_records(self.dir, kinds={"D"}, fingerprint="fp-eng"))
        self.assertEqual(len(recs), 1)
        m = recs[0]["meta"]
        self.assertEqual((m["spec_ta"], m["spec_to"], m["spec_wa"], m["spec_wo"], m["spec_t"], m["spec_c"]),
                         (12, 15, 3, 4, 1004.25, 0.875))
        self.assertEqual(m["chg"], [7, 12])
        self.assertEqual(m["reply"], 5)
        self.assertEqual(len(recs[0]["arrays"]["ids"]), 32)

    def test_a_d_record_without_the_step_2_fields_still_reads(self):
        # backward compatibility: records written before the drafter state / change rate lack them; the reader tolerates that
        meta = {"req": "e1-2", "t": 1000.5, "ord": 64, "layer": 3, "reply": 1}
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "eng-00000001-00000001.cap"), "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(encode_record("D", meta, {"ids": ("i4", array.array("i", range(32))),
                                              "logits": ("f4", array.array("f", range(32)))}))
        recs = list(capture_read.iter_records(self.dir, kinds={"D"}, fingerprint="fp-eng"))
        self.assertIsNone(recs[0]["meta"].get("spec_ta"))
        self.assertIsNone(recs[0]["meta"].get("chg"))

    def test_the_engine_packed_arrays_re_encode_to_the_same_bytes(self):
        body = bytes.fromhex(GOLDEN_D_HEX)[8:]
        self.assertEqual(body[0], 4)                                # kind D
        jlen = int.from_bytes(body[1:5], "little")
        meta = json.loads(body[5:5 + jlen])
        raw = body[5 + jlen:]                                       # 32 ids then 32 logits, raw
        self.assertEqual(len(raw), 256)
        rebuilt = encode_record("D", {k: v for k, v in meta.items() if k != "arrays"},
                                {"ids": ("i4", array.array("i", raw[:128])), "logits": ("f4", array.array("f", raw[128:]))})
        rbody = rebuilt[8:]
        rj = int.from_bytes(rbody[1:5], "little")
        self.assertEqual(rbody[5 + rj:], raw)                       # the arrays, byte for byte
        self.assertEqual(json.loads(rbody[5:5 + rj])["arrays"], [["ids", "i4", 32], ["logits", "f4", 32]])

    def test_engine_names_are_ring_members_and_other_names_are_not(self):
        for good in ("seg-00000001.cap", "eng-00000001-00000002.cap", "eng-12345678-00000003.cap"):
            self.assertTrue(is_segment_name(good), good)
        for bad in ("eng-1-2.part", "eng-x-2.cap", "eng-1.cap", "seg-x.cap", "other-1.cap", "seg-1.part", "eng-1-2-3.cap"):
            self.assertFalse(is_segment_name(bad), bad)


# A C record packed by the engine's C++ packer (include/strata/capture/record_pack.hpp), from tools/capture/capture_act_pack_test.cpp:
# req "e1-2-0", t 1000.5, n 5 rows, produced 6 tokens, reply 7 (the per-reply id), every 4, hidden 8, layers 0/4/8,
# sums (l*100+i)-1.5, counts 5/5/5.  Pinned here so the reader is checked against the engine's bytes, not against this
# file's own encoder.
GOLDEN_C_HEX = (
    "ff000000e1be2a8c038e0000007b22726571223a2265312d322d30222c2274223a313030302e3530302c226e223a352c2270726f6475636564223a362c"
    "227265706c79223a372c226576657279223a342c2268696464656e223a382c226c6179657273223a5b302c342c385d2c22617272617973223a5b5b2273756d73"
    "222c226634222c32345d2c5b22636f756e7473222c226934222c335d5d7d0000c0bf000000bf0000003f0000c03f0000204000006040000090400000b0400000"
    "c5420000c7420000c9420000cb420000cd420000cf420000d1420000d3420080464300804743008048430080494300804a4300804b4300804c4300804d4305000000"
    "0500000005000000")


class EngineActivationSummaries(TempFolder):
    """The engine's C records (SPEC-capture section C, the activation summaries): one per answer, the layer set, the hidden
    size, the sums and the counts - as the reader and the trainer's helper see them."""

    def test_golden_c_record_from_the_engine_packer_reads_back(self):
        os.makedirs(self.dir)
        path = os.path.join(self.dir, "eng-00000001-00000001.cap")
        with open(path, "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(bytes.fromhex(GOLDEN_C_HEX))
        recs = list(capture_read.iter_records(self.dir, kinds={"C"}, fingerprint="fp-eng"))
        self.assertEqual(len(recs), 1)
        meta = recs[0]["meta"]
        self.assertEqual((meta["req"], meta["t"], meta["n"], meta["produced"], meta["reply"], meta["every"], meta["hidden"],
                          meta["layers"]),
                         ("e1-2-0", 1000.5, 5, 6, 7, 4, 8, [0, 4, 8]))
        self.assertEqual(recs[0]["arrays"]["sums"].tolist(), [(s * 100 + i) - 1.5 for s in range(3) for i in range(8)])
        self.assertEqual(recs[0]["arrays"]["counts"].tolist(), [5, 5, 5])

    def test_activation_summaries_helper_joins_the_layer_set(self):
        os.makedirs(self.dir)
        path = os.path.join(self.dir, "eng-00000002-00000001.cap")
        with open(path, "wb") as f:
            f.write(encode_header("fp-eng", "qwen", 1, 1000.0))
            f.write(bytes.fromhex(GOLDEN_C_HEX))
        sums = capture_read.activation_summaries(self.dir, fingerprint="fp-eng")
        self.assertEqual(len(sums), 1)
        s = sums[0]
        self.assertEqual((s["req"], s["n"], s["produced"], s["every"], s["hidden"], s["layers"]),
                         ("e1-2-0", 5, 6, 4, 8, [0, 4, 8]))
        self.assertEqual(s["counts"], {0: 5, 4: 5, 8: 5})
        self.assertEqual(s["sums"][0].tolist(), [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
        self.assertEqual(s["sums"][4].tolist(), [98.5, 99.5, 100.5, 101.5, 102.5, 103.5, 104.5, 105.5])
        self.assertEqual(s["sums"][8].tolist(), [198.5, 199.5, 200.5, 201.5, 202.5, 203.5, 204.5, 205.5])

    def test_the_engine_packed_arrays_re_encode_to_the_same_bytes(self):
        body = bytes.fromhex(GOLDEN_C_HEX)[8:]
        self.assertEqual(body[0], 3)                                # kind C
        jlen = int.from_bytes(body[1:5], "little")
        meta = json.loads(body[5:5 + jlen])
        raw = body[5 + jlen:]                                       # 24 sums then 3 counts, raw
        self.assertEqual(len(raw), 24 * 4 + 3 * 4)
        rebuilt = encode_record("C", {k: v for k, v in meta.items() if k != "arrays"},
                                {"sums": ("f4", array.array("f", raw[:96])), "counts": ("i4", array.array("i", raw[96:]))})
        rbody = rebuilt[8:]
        rj = int.from_bytes(rbody[1:5], "little")
        self.assertEqual(rbody[5 + rj:], raw)                       # the arrays, byte for byte
        self.assertEqual(json.loads(rbody[5:5 + rj])["arrays"], [["sums", "f4", 24], ["counts", "i4", 3]])


class Ring(TempFolder):
    def test_size_cap_drops_the_oldest_segments(self):
        limit = 200 << 10
        c = cap.Capture(self.dir, "fp", turn_id=TURN, cap_bytes=limit)
        prompt = CONV_A + list(range(100, 2600))           # about 10 KB of ids per record
        for _ in range(60):
            c.request(prompt, [1, 2], "stop", {})
        c.close()
        total = sum(os.path.getsize(p) for p in capture_read.segment_paths(self.dir))
        self.assertLessEqual(total, limit)
        seqs = [capture_read.read_segment_header(p)["seq"] for p in capture_read.segment_paths(self.dir)]
        self.assertGreater(seqs[0], 1)                      # the first segments went
        kept = [r["meta"]["req"] for r in capture_read.iter_records(self.dir, kinds={"A"})]
        self.assertTrue(kept and kept[-1].endswith("-00000060"))

    def test_limit_is_the_smaller_of_gib_and_a_sixteenth_of_free(self):
        usage = mock.Mock(free=32 << 30)
        with mock.patch.object(cap.shutil, "disk_usage", return_value=usage):
            self.assertEqual(cap.Capture(self.dir, "fp", gib=4.0, start=False)._cap(), 2 << 30)   # free/16 = 2 GiB
        usage = mock.Mock(free=128 << 30)
        with mock.patch.object(cap.shutil, "disk_usage", return_value=usage):
            self.assertEqual(cap.Capture(self.dir, "fp", gib=4.0, start=False)._cap(), 4 << 30)   # gib is the smaller
            self.assertEqual(cap.Capture(self.dir, "fp", gib=0.25, start=False)._cap(), (1 << 30) // 4)

    def test_segments_unwritten_past_the_age_go_at_open(self):
        os.makedirs(self.dir)
        old = os.path.join(self.dir, "seg-00000001.cap")
        new = os.path.join(self.dir, "seg-00000002.cap")
        for p in (old, new):
            with open(p, "wb") as f:
                f.write(encode_header("fp", "m", 1, time.time()))
        past = time.time() - 15 * 86400
        os.utime(old, (past, past))
        c = cap.Capture(self.dir, "fp", max_age_d=14, start=False)
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.exists(new))
        self.assertEqual(c._seq, 3)
        c.close()

    def test_settings_are_off_unless_asked_and_validated(self):
        target = os.path.join(self.tmp, "should-not-exist")
        self.assertIsNone(cap.settings({"capture_path": target}, {}))
        self.assertFalse(os.path.exists(target))
        self.assertIsNone(cap.settings({"capture": False}, {"STRATA_CAPTURE": "0"}))
        on = cap.settings({"capture_path": target}, {"STRATA_CAPTURE": "1"})
        self.assertEqual((on["gib"], on["max_age_d"]), (4.0, 14.0))
        self.assertTrue(os.path.isdir(target))
        self.assertIsNotNone(cap.settings({"capture": True, "capture_path": self.dir}, {}))
        for bad in ({"capture": "yes"}, {"capture": True, "capture_gib": 0}, {"capture": True, "capture_max_age_d": -1},
                    {"capture": True, "capture_path": "x\x01y"}):
            with self.assertRaises(ValueError):
                cap.settings(bad, {})


class ChildEnvCapture(TempFolder):
    """25 Dec: the test engine's D records landed in the production ring - the server overrode the engine's
    STRATA_CAPTURE_DIR from the config's capture_path even when the key was unset (the default ring was the value).
    Only a capture_path that is set and non-empty may override the environment."""

    def _env(self, cfg):
        from serve.server import child_env
        os.environ["STRATA_CAPTURE"] = "1"
        self.addCleanup(os.environ.pop, "STRATA_CAPTURE", None)
        return child_env(cfg)

    def test_unset_capture_path_keeps_the_engine_env(self):
        mine = os.path.join(self.tmp, "mine")
        env = self._env({"capture": True, "env": {"STRATA_CAPTURE_DIR": mine}})
        self.assertEqual(env["STRATA_CAPTURE"], "1")
        self.assertEqual(env["STRATA_CAPTURE_DIR"], mine)          # the engine's own setting stands

    def test_blank_capture_path_keeps_the_engine_env(self):
        mine = os.path.join(self.tmp, "mine")
        env = self._env({"capture": True, "capture_path": "  ", "env": {"STRATA_CAPTURE_DIR": mine}})
        self.assertEqual(env["STRATA_CAPTURE_DIR"], mine)

    def test_set_capture_path_overrides(self):
        target = os.path.join(self.tmp, "ring")
        env = self._env({"capture": True, "capture_path": target,
                         "env": {"STRATA_CAPTURE_DIR": os.path.join(self.tmp, "mine")}})
        self.assertEqual(env["STRATA_CAPTURE_DIR"], os.path.abspath(target))
        self.assertTrue(os.path.isdir(target))


class Regenerate(TempFolder):
    def test_same_prompt_is_replaced_and_the_continued_answer_is_kept(self):
        c = cap.Capture(self.dir, "fp", turn_id=TURN)
        c.request(CONV_A + [40], [50, 51, 52, 53], "stop", {})      # first answer
        c.request(CONV_A + [40], [60, 61, 62, 63], "stop", {})      # a regenerate of the same prompt
        c.request(CONV_A + [40, 60, 61, 62, 63, 41], [70], "stop", {})  # the conversation continues with the second answer
        c.close()
        pairs = capture_read.preference_pairs(self.dir)
        self.assertEqual(len(pairs), 1)
        recs = {r["meta"]["req"]: r for r in capture_read.iter_records(self.dir, kinds={"A"})}
        first, second = sorted(recs)[0], sorted(recs)[1]
        self.assertEqual(pairs[0]["chosen"], second)
        self.assertEqual(pairs[0]["rejected"], first)

    def test_continuing_without_the_raw_answer_keeps_the_latest(self):
        # the next prompt holds the answer re-encoded (thinking dropped), not its raw ids: the latest member is kept
        r = cap.Regenerates()
        p = ids(CONV_A + [40])
        self.assertEqual(r.observe("a", "c", p, ids([90, 91, 50, 51])), [])
        self.assertEqual(r.observe("b", "c", p, ids([90, 92, 60, 61])), [{"type": "replaced", "req": "a", "by": "b", "conv": "c"}])
        self.assertEqual([e["type"] for e in r.observe("c", "c", p, ids([90, 93, 70, 71]))], ["replaced"])
        ev = r.observe("d", "c", ids(CONV_A + [40, 70, 71, 41]), ids([1]))
        self.assertEqual(sorted((e["req"], e["over"]) for e in ev), [("c", "a"), ("c", "b")])

    def test_an_earlier_answer_found_in_the_prompt_is_kept(self):
        r = cap.Regenerates()
        p = ids(CONV_A + [40])
        r.observe("a", "c", p, ids([50, 51]))
        r.observe("b", "c", p, ids([60, 61]))
        ev = r.observe("d", "c", ids(CONV_A + [40, 50, 51, 41]), ids([1]))
        self.assertEqual([(e["req"], e["over"]) for e in ev], [("a", "b")])

    def test_a_different_next_prompt_does_not_resolve(self):
        r = cap.Regenerates()
        p = ids(CONV_A + [40])
        r.observe("a", "c", p, ids([50]))
        r.observe("b", "c", p, ids([60]))
        self.assertEqual(r.observe("d", "c", ids(CONV_A + [41, 42]), ids([1])), [])   # an edited message: not a continuation

    def test_other_conversation_makes_no_pair(self):
        r = cap.Regenerates()
        self.assertEqual(r.observe("a", "conv-1", ids(CONV_A + [40]), ids([50, 51, 52, 53])), [])
        self.assertEqual(r.observe("b", "conv-2", ids(CONV_B + [40]), ids([50, 51, 52, 53])), [])
        # conv-2's prompt contains conv-1's answer: no pair, because the conversation differs
        self.assertEqual(r.observe("c", "conv-2", ids(CONV_B + [50, 51, 52, 53]), ids([1])), [])
        self.assertEqual(r.observe("d", None, ids(CONV_A + [40]), ids([9])), [])

    def test_id_runs_must_be_whole_ids(self):
        # the bytes of the id run [1 2] occur at offset 2, which is not an id boundary: not a match
        hay = b"\x00\x00" + ids([1, 2]) + b"\x00\x00"
        self.assertFalse(cap._ids_contain(hay, ids([1, 2])))
        self.assertTrue(cap._ids_contain(ids([5, 1, 2, 9]), ids([1, 2])))
        self.assertFalse(cap._ids_contain(ids([5]), b""))


class Queue(TempFolder):
    def test_a_full_queue_drops_and_counts_and_never_blocks(self):
        c = cap.Capture(self.dir, "fp", queue_max=2, start=False)     # no writer: the queue fills
        t0 = time.time()
        results = [c.request(CONV_A, [1], "stop", {}) for _ in range(5)]
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual(results, [True, True, False, False, False])
        self.assertEqual(c.dropped, 3)
        self.assertEqual(c.status(), "capture: 0 KB written, 3 dropped")
        c.close()


class Server(TempFolder):
    def test_a_served_request_is_recorded_and_off_writes_nothing(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello there", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}).encode()
        with contextlib.closing(urllib.request.urlopen(urllib.request.Request(
                base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=30)) as r:
            self.assertEqual(r.status, 200)
        self.assertIsNone(svc.capture)                       # off: nothing was set up, nothing written
        svc.capture = cap.Capture(self.dir, "fp", model="m", turn_id=TURN)
        with contextlib.closing(urllib.request.urlopen(urllib.request.Request(
                base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=30)) as r:
            self.assertEqual(r.status, 200)
        svc.capture.close()
        recs = list(capture_read.iter_records(self.dir, kinds={"A"}))
        self.assertEqual(len(recs), 1)
        self.assertGreater(recs[0]["meta"]["n_prompt"], 0)
        self.assertGreater(recs[0]["meta"]["n_answer"], 0)
        self.assertEqual(len(recs[0]["arrays"]["prompt"]), recs[0]["meta"]["n_prompt"])
        self.assertEqual(len(recs[0]["arrays"]["answer"]), recs[0]["meta"]["n_answer"])


# The engine's cold-expert frames (SPEC section E).  The golden frame is the output of src/core/capture_cold_test.cpp (the C++
# packer, built with g++ alone): the same record, byte for byte, as encode_record writes it.
COLD_GOLDEN = ("9c000000fb70df4305870000007b226c61796572223a332c22657870657274223a31372c22746f6b656e223a302c227265706c79223a302c227374616e64696e"
               "223a2d312c227374616e64696e5f72756c65223a226f6666222c226e5f656d6264223a342c226e5f6f7574223a342c22617272617973223a5b5b22"
               "78222c226632222c345d2c5b2279222c226632222c345d5d7d003c00c000380000ff7b00680000003c")


class ColdFrames(unittest.TestCase):
    META = {"layer": 3, "expert": 17, "token": 0, "reply": 0, "standin": -1, "standin_rule": "off", "n_embd": 4, "n_out": 4}
    X = bytes([0x00, 0x3C, 0x00, 0xC0, 0x00, 0x38, 0x00, 0x00])   # fp16 1.0, -2.0, 0.5, 0.0 (little-endian)
    Y = bytes([0xFF, 0x7B, 0x00, 0x68, 0x00, 0x00, 0x00, 0x3C])   # fp16 65504, 2048, 0.0, 1.0

    def test_packer_matches_the_cpp_golden_bytes(self):
        frame = encode_record("E", self.META, {"x": ("f2", self.X), "y": ("f2", self.Y)})
        self.assertEqual(frame.hex(), COLD_GOLDEN)

    def test_reader_hands_each_frame_to_the_hook(self):
        got = []

        class Sink:
            def add_engine_record(self, kind, meta, arrays):
                got.append((kind, meta, arrays))
                return True

        r, w = os.pipe()
        with os.fdopen(w, "wb") as f:
            f.write(bytes.fromhex(COLD_GOLDEN) * 2)
        n = cap.read_engine_frames(r, lambda: Sink())
        self.assertEqual(n, 2)
        kind, meta, arrays = got[0]
        self.assertEqual(kind, "E")
        self.assertEqual(meta["layer"], 3)
        self.assertEqual(meta["expert"], 17)
        self.assertEqual(meta["standin"], -1)
        self.assertEqual(meta["standin_rule"], "off")       # the golden frame: stand-in rule off (no stand-in)
        self.assertEqual(arrays["x"], ("f2", self.X))      # the hook takes (dtype, data)
        self.assertEqual(arrays["y"], ("f2", self.Y))

    def test_reader_stops_at_a_bad_crc_and_with_no_capture_takes_nothing(self):
        bad = bytearray(bytes.fromhex(COLD_GOLDEN))
        bad[-1] ^= 0x01
        r, w = os.pipe()
        with os.fdopen(w, "wb") as f:
            f.write(bytes(bad))
        self.assertEqual(cap.read_engine_frames(r, lambda: None), 0)
        r, w = os.pipe()
        with os.fdopen(w, "wb") as f:
            f.write(bytes.fromhex(COLD_GOLDEN))
        self.assertEqual(cap.read_engine_frames(r, lambda: None), 0)

    def test_engine_pipe_only_with_STRATA_CAPTURE_1(self):
        with mock.patch.dict(os.environ, {"STRATA_CAPTURE": "0"}):
            self.assertIsNone(cap.engine_pipe())
        with mock.patch.dict(os.environ, {"STRATA_CAPTURE": "1"}):
            r, w = cap.engine_pipe()
            os.close(r)
            os.close(w)


if __name__ == "__main__":
    unittest.main()
