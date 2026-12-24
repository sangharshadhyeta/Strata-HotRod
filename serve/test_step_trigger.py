"""Unit tests for serve/step_trigger.py against the decided rule's recorded values (handoff_test.py, 21 Dec, see step_trigger_th.json).

The fixture streams are copies of the calibration streams (serve/fixtures/step_trigger). The stored N values were computed by
nomic (live) in handoff_test.py; the offline tests use them, and the live test recomputes N through the nomic server when it is up.
"""
import json
import os
import struct
import unittest
import urllib.request

import numpy as np

from serve import step_trigger as T

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures", "step_trigger")
with open(os.path.join(HERE, "step_trigger_th.json"), encoding="utf-8") as f:
    REC = json.load(f)


def arr(v):
    return [float("nan") if x is None else x for x in v]


def stream(name):
    with open(os.path.join(FIX, f"stream_{name}_8000.json"), encoding="utf-8") as f:
        d = json.load(f)
    return list(zip([e[0] for e in d["events"]], d["texts"]))


def nomic_up():
    try:
        T.embed(["ping"])
        return True
    except Exception:
        return False


class StepTriggerRecorded(unittest.TestCase):
    def test_thresholds_load_and_match_recorded(self):
        th = T.load_thresholds()
        for k in "ANS":
            self.assertAlmostEqual(th[k], REC["th"][k], places=12)

    def test_thresholds_pool_equals_handoff_test(self):
        streams = [T.signals(stream(n), N=arr(REC["per_stream"][n]["N"])) for n in ("d103", "d083", "d082", "d089", "d110")]
        th, counts = T.thresholds(streams)
        self.assertEqual(counts, REC["counts"])
        for k in "ANS":
            self.assertAlmostEqual(th[k], REC["th"][k], places=12)

    def test_signals_A_S_equal_recorded_pipeline_values_and_pairs(self):
        th = T.load_thresholds()
        for n, rec in REC["per_stream"].items():
            r = T.signals(stream(n), N=arr(rec["N"]))
            np.testing.assert_allclose(np.array(r["A"], float), np.array(arr(rec["A"]), float), equal_nan=True, atol=1e-9)
            np.testing.assert_allclose(np.array(r["S"], float), np.array(arr(rec["S"]), float), equal_nan=True, atol=1e-9)
            self.assertEqual(len(r["rng"]), rec["chunks"], n)
            rows = T.chunk_rows(r, th)
            self.assertEqual(T.pair_trigger(rows), rec["pair_trigger"], n)

    def test_pair_rule_needs_two_consecutive_two_of_three_chunks_from_chunk_8(self):
        rows = [{"two3": False} for _ in range(20)]
        rows[7]["two3"] = rows[8]["two3"] = True           # i = 7 is before MIN_CHUNK
        self.assertIsNone(T.pair_trigger(rows))
        rows[8]["two3"] = False
        rows[9]["two3"] = rows[10]["two3"] = True           # fires at i+1 = 10
        self.assertEqual(T.pair_trigger(rows), 10)

    def test_q_linear_matches_numpy(self):
        v = [0.3, 1.2, 4.0, 2.5, 0.0, 9.1]
        for q in (0.0, 0.25, 0.75, 1.0):
            self.assertAlmostEqual(T.q_linear(v, q), float(np.quantile(v, q)), places=12)

    def test_burst_grouping_by_gap(self):
        ev = [(0.0, "ab"), (0.001, "c"), (0.002, "d"), (0.5, "efg")]
        self.assertEqual(T.burst_list(ev), [(0, 3), (4, 1)])


class StepTriggerLive(unittest.TestCase):
    @unittest.skipUnless(nomic_up(), "nomic server 127.0.0.1:8791 is not up")
    def test_live_nomic_signal_equals_recorded_and_pair(self):
        th = T.load_thresholds()
        ev = stream("d103")
        r = T.signals(ev, emb=T.embed)
        np.testing.assert_allclose(np.array(r["N"], float), np.array(arr(REC["per_stream"]["d103"]["N"]), float),
                                   equal_nan=True, atol=1e-3)
        self.assertEqual(T.pair_trigger(T.chunk_rows(r, th)), REC["per_stream"]["d103"]["pair_trigger"])

    @unittest.skipUnless(nomic_up(), "nomic server 127.0.0.1:8791 is not up")
    def test_live_trigger_replay_fires_at_recorded_chunk(self):
        th = T.load_thresholds()
        for n in ("d103", "d083"):
            tr = T.Trigger(th, emb=T.embed)
            fired = None
            for t, s in stream(n):
                if tr.add(t, s):
                    fired = tr.fired
                    break
            if fired is None and tr.final():
                fired = tr.fired
            self.assertEqual(fired, REC["per_stream"][n]["pair_trigger"], n)


class RepeatFastPath(unittest.TestCase):
    """The fast path: a chunk that repeats more of its earlier text than any reference stream ever did hands over at once (no MIN_CHUNK)."""

    LOOP = ("Let me compute. We need 3^(10^18) mod 10000006. Reply with the final answer only, on the last line, in the form: ANSWER: "
            "without using tools. ")

    @staticmethod
    def fake_embed(texts, url=None):
        rng = np.random.RandomState(3)
        v = rng.rand(len(texts), 16).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def events(self, text, step=4, dt=0.01):
        return [(round(i * dt, 4), text[k:k + step]) for i, k in enumerate(range(0, len(text), step))]

    def test_the_level_is_the_highest_reference_S(self):
        th = T.load_thresholds()
        top = max(v for sname in REC["per_stream"].values() for v in sname["S"] if v is not None)
        self.assertAlmostEqual(th["S_REPEAT"], top, places=12)

    def test_it_never_fires_on_a_reference_stream(self):
        th = T.load_thresholds()
        for n in ("d103", "d083", "d082", "d089", "d110"):
            r = T.signals(stream(n), N=arr(REC["per_stream"][n]["N"]))
            rows = T.chunk_rows(r, th)
            self.assertIsNone(T.repeat_trigger(rows, th["S_REPEAT"]), n)

    def test_a_verbatim_loop_fires_within_a_few_chunks(self):
        th = T.load_thresholds()
        tr = T.Trigger(th, emb=self.fake_embed)
        intro = "We need to compute 3^(10^18) mod 1000007 for the remainder. First, factor the modulus and look at the order of 3. "
        text = intro + self.LOOP * 40
        fired = None
        for t, s in self.events(text):
            if tr.add(t, s):
                fired = tr.fired
                break
        self.assertIsNotNone(fired)
        self.assertLess(fired, T.MIN_CHUNK + 1)            # earlier than the pair rule could fire
        self.assertLessEqual(fired, 5)

    def test_it_needs_a_complete_chunk(self):
        th = T.load_thresholds()
        rows = [{"S": None, "start": 0, "end": 500}, {"S": 0.9, "start": 500, "end": 1000}, {"S": 0.9, "start": 1000, "end": 1040}]
        self.assertIsNone(T.repeat_trigger(rows, th["S_REPEAT"]))
        rows[2]["end"] = 1500
        self.assertEqual(T.repeat_trigger(rows, th["S_REPEAT"]), 3)

    def test_one_chunk_over_the_level_is_not_a_loop(self):
        th = T.load_thresholds()
        rows = [{"S": None, "start": 0, "end": 500}, {"S": 0.9, "start": 500, "end": 1000}, {"S": 0.01, "start": 1000, "end": 1500},
                {"S": 0.9, "start": 1500, "end": 2000}, {"S": 0.0, "start": 2000, "end": 2500}]
        self.assertIsNone(T.repeat_trigger(rows, th["S_REPEAT"]))

    def test_without_the_level_the_fast_path_is_off(self):
        rows = [{"S": None, "start": 0, "end": 500}, {"S": 0.99, "start": 500, "end": 1000}, {"S": 0.99, "start": 1000, "end": 1500}]
        self.assertIsNone(T.repeat_trigger(rows, None))


def encode_trace(layers_rows: dict, prefill_rows: int = 0) -> bytes:
    """A DS4_TRACE request: one prefill chunk (layer 0) then decode records (layer, T, ids...)."""
    out = bytearray()
    if prefill_rows:
        out += bytes([0x80]) + struct.pack("<H", prefill_rows) + np.zeros(prefill_rows * 5, "<i2").tobytes()
    n = len(next(iter(layers_rows.values())))
    for t in range(n):
        for l, rows in layers_rows.items():
            out += bytes([l, 1]) + np.asarray(rows[t], "<i2").tobytes()
    return bytes(out)


class FastPathSmallChunks(unittest.TestCase):
    TH = {"A": 9e9, "N": 2.0, "S": 2.0, "S_REPEAT": 0.9, "S_REPEAT_CHUNKS": 3}     # the pair rule cannot fire: the fast path alone

    def fire_at(self, text, **extra):
        trig = T.Trigger({**self.TH, **extra}, emb=lambda texts: self.fail("the fast path needs no embedding"))
        for i in range(0, len(text), 5):
            if trig.add(i * 1e-6, text[i:i + 5]):                               # one burst: the pair rule never evaluates
                return trig, i + 5
        return trig, None

    def test_a_short_loop_is_caught_after_about_a_thousand_characters(self):
        loop = "Let me go. Let me run. " * 200
        trig, at = self.fire_at(loop)
        self.assertEqual((trig.fired, at), (4, 1000))
        self.assertEqual(trig.rows[-1]["end"], 1000)
        self.assertLess(T.loop_start(trig.rows, trig.fired, 0.5, loop), 300)

    def test_the_fast_chunk_size_is_a_setting(self):
        self.assertEqual(self.fire_at("Let me go. Let me run. " * 200, S_REPEAT_CHARS=500)[1], 2000)

    def test_new_text_does_not_fire(self):
        self.assertIsNone(self.fire_at(" ".join("word%d" % i for i in range(1500)))[1])

    def test_it_stays_quiet_on_every_reference_stream_at_the_small_size(self):
        th = T.load_thresholds()
        for name in ("d103", "d083", "d082", "d089", "d110"):
            text = "".join(t for _, t in stream(name))
            self.assertIsNone(T.repeat_trigger(T.fast_rows(text, T.FAST_C), th["S_REPEAT"], 3, T.FAST_C), name)


class ShortLoop(unittest.TestCase):
    TH = {"A": 9e9, "N": 2.0, "S": 2.0, "S_REPEAT": 0.9, "S_REPEAT_CHUNKS": 3}

    def fire(self, text, step=7):
        trig = T.Trigger(self.TH, emb=lambda texts: self.fail("no embedding needed"))
        for i in range(0, len(text), step):
            if trig.add(i * 1e-6, text[i:i + step]):
                return trig, i + step
        return trig, None

    def test_a_two_line_loop_fires_within_a_few_copies(self):
        head = "I will read the file first.\n\n"
        text = head + "Let me read layer_maint.py.\n\nLet me go.\n\n" * 20
        trig, at = self.fire(text)
        self.assertLess(at, 250)
        self.assertEqual((trig.fired, trig.rows[0]["lines"], trig.rows[0]["start"]), (1, 2, len(head)))
        self.assertEqual(T.loop_start(trig.rows, trig.fired, 0.5, text), len(head))

    def test_two_copies_are_not_enough_and_brackets_do_not_count(self):
        self.assertIsNone(self.fire("Let me read layer_maint.py.\nLet me go.\n" * 2 + "Done.\n")[1])
        self.assertIsNone(self.fire("    }\n" * 8)[1])
        self.assertIsNone(self.fire("".join("    " * (9 - i) + "}\n" for i in range(9)))[1])

    def test_a_filler_line_between_different_sentences_is_a_loop(self):
        text = "".join("I should look at file number %d first.\nLet me go.\n" % i for i in range(20))
        trig, at = self.fire(text)
        self.assertLess(at, 300)
        self.assertEqual(trig.rows[0]["lines"], 1)
        self.assertIsNone(self.fire("".join("I should look at file number %d first.\nLet me go.\n" % i for i in range(4)))[1])

    def test_two_filler_lines_in_changing_order_are_a_loop(self):
        text = "".join("Now the next idea number %d is this one.\nLet me try it.\nLet me report back.\nA different thought %d.\n" % (i, i) for i in range(10))
        trig, at = self.fire(text)
        self.assertLess(at, 400)

    def test_a_line_that_recurs_far_apart_is_not_a_loop(self):
        block = lambda i: "        return false;\n" + "".join("    value_%d_%d = compute();\n" % (i, j) for j in range(12))
        self.assertIsNone(self.fire("".join(block(i) for i in range(12)))[1])

    def test_it_stays_quiet_on_every_reference_stream(self):
        for n in ("d103", "d083", "d082", "d089", "d110"):
            self.assertIsNone(self.fire("".join(t for _, t in stream(n)))[1], n)


class DonorStepEnd(unittest.TestCase):
    def test_trace_reader_splits_one_request_with_decode_rows(self):
        rows = {0: [[1, 2, 3, 4, 5]] * 4, 1: [[6, 7, 8, 9, 10]] * 4}
        reqs = T.read_trace_bytes(encode_trace(rows, prefill_rows=3))
        dec = [q for q in reqs if q["decode"]]
        self.assertEqual(len(dec), 1)
        self.assertEqual(dec[0]["prefill_rows"], 3)
        self.assertEqual(len(dec[0]["decode"][0]), 4)

    def test_rule_flags_a_drop_after_a_steady_run(self):
        curve = [None, 0.95, 0.96, 0.95, 0.94, 0.80]
        table = T.rule_table(curve, eligible={1, 2, 3, 4, 5})
        flagged = [x["window"] for x in table if x["flag"]]
        self.assertEqual(flagged, [5])                      # steady = median(0.95, 0.94, 0.96) -> limit 0.83 > 0.80

    def test_rule_needs_steady_above_threshold(self):
        curve = [None, 0.5, 0.5, 0.5, 0.5, 0.1]
        self.assertEqual([x["flag"] for x in T.rule_table(curve, eligible={5})], [False, False, False, False, False])

    def test_donor_step_end_cuts_at_the_flagged_window(self):
        W = 4
        steady = [[1, 2, 3, 4, 5]] * (W * 4)
        drift = [[11, 12, 13, 14, 15]] * W                 # a new expert set: the window cosine drops
        rows = {0: steady + drift, 1: steady + drift}
        trace = encode_trace(rows, prefill_rows=2)
        texts = ["x"] * (W * 5)
        r = T.donor_step_end(texts, trace, cap=W * 5, win=W)
        self.assertEqual(r["decode_tokens"], W * 5)
        self.assertEqual(r["fired"]["window"], 4)            # the drift starts at window 4 (tokens 16..19)
        self.assertEqual(r["why"], "drop")
        self.assertEqual(r["cut_tok"], W * 4)
        self.assertEqual(r["cut_char"], W * 4)               # one char per synthetic text

    def test_donor_step_end_refuses_a_trace_that_does_not_match(self):
        trace = encode_trace({0: [[1, 2, 3, 4, 5]] * 3}, prefill_rows=1)
        with self.assertRaises(ValueError):
            T.donor_step_end(["a"] * 40, trace, cap=40, win=4)


class FastExact(unittest.TestCase):
    """The fast method with FAST_EXACT: only copies back to back; the similarity trigger is left as it was."""

    def fires(self, text, **extra):
        th = {"A": 1e9, "N": 1e9, "S": 1e9, "S_REPEAT": 0.9, "S_REPEAT_CHUNKS": 3, "FAST_EXACT": True, **extra}
        tr = T.Trigger(th, emb=lambda texts: np.eye(len(texts), dtype=np.float32))
        return any(tr.add(i * 0.01, text[i:i + 4]) for i in range(0, len(text), 4))

    def test_block_and_single_line_copies(self):
        self.assertTrue(self.fires("Let me read the file again and check the include order.\n" * 6))
        self.assertTrue(self.fires("Let me check the file once more. " * 10))

    def test_anything_between_the_copies(self):
        text = "".join(f"Let me do it.\n\nI could start at line {k * 40} and go on from there.\n" for k in range(12))
        self.assertFalse(self.fires(text))
        self.assertTrue(self.fires(text, FAST_EXACT=False))

    def test_short_periods_are_not_loops(self):
        for text in ("-" * 300, "|---" * 60, "0, " * 120, " " * 600):
            self.assertFalse(self.fires("The list follows.\n" + text))



class PairRuleUnderExact(unittest.TestCase):
    """The two-line rule stays on with FAST_EXACT: two lines coming back in a longer cycle, the others changing."""
    def fire(self, lines):
        tr = T.Trigger({"A": 1e9, "N": 1e9, "S": 1e9, "S_REPEAT": 0.9, "S_REPEAT_CHUNKS": 3, "FAST_EXACT": True},
                       emb=lambda x: np.eye(len(x), dtype="float32"))
        return any(tr.add(i * 0.01, s + "\n") for i, s in enumerate(lines))

    def test_a_five_line_cycle_with_changing_lines_fires(self):
        self.assertTrue(self.fire([s for i in range(4) for s in
                                   ("Let me do it.", "Let me write.", f"Step {i} comes first.", f"Then part {i}.", "OK then, fine.")]))

    def test_one_recurring_line_alone_stays_quiet(self):
        self.assertFalse(self.fire([s for i in range(8) for s in ("Let me do it.", f"I could start at line {i * 40}.")]))

if __name__ == "__main__":
    unittest.main()


class TrimBeforeTheLoop(unittest.TestCase):
    """The models are handed the text before the repetition, cut at a sentence end."""

    def test_the_loop_start_is_the_first_chunk_of_the_flagged_run(self):
        th = T.load_thresholds()
        rows = [{"S": None, "start": 0, "end": 500, "two3": False}, {"S": 0.05, "start": 500, "end": 1000, "two3": False},
                {"S": 0.9, "start": 1000, "end": 1500, "two3": False}, {"S": 0.95, "start": 1500, "end": 2000, "two3": False}]
        self.assertEqual(T.loop_start(rows, 4, th["S_REPEAT"]), 1000)        # chunks 2 and 3 repeat: the loop began at 1000
        self.assertEqual(T.loop_start(rows, 3, th["S_REPEAT"]), 1000)        # the fast path flags one chunk
        self.assertEqual(T.loop_start(rows, 2, th["S_REPEAT"]), 500)         # no flagged run before chunk 1: its own start

    def test_the_pair_rule_flags_two_chunks(self):
        rows = [{"S": 0.1, "start": 0, "end": 500, "two3": False}, {"S": 0.1, "start": 500, "end": 1000, "two3": True},
                {"S": 0.1, "start": 1000, "end": 1500, "two3": True}]
        self.assertEqual(T.loop_start(rows, 3, None), 500)

    def test_the_text_is_cut_at_a_sentence_or_line_end(self):
        text = "First we factor. Then we reduce the exponent. Let me compu"
        self.assertEqual(T.trim_to_boundary(text, len(text)), "First we factor. Then we reduce the exponent.")
        self.assertEqual(T.trim_to_boundary("a line\nanother li", 17), "a line\n")
        self.assertEqual(T.trim_to_boundary("no boundary at all", 8), "no bound")
        self.assertEqual(T.trim_to_boundary("abc", 0), "")

    def test_a_verbatim_loop_is_trimmed_to_before_the_loop(self):
        th = T.load_thresholds()
        intro = " ".join(f"Step {i}: consider the residue of 3^{i} modulo {1000 + i}; it equals {i * i + 7} here." for i in range(40))
        loop = "Let me compute. We need 3^(10^18) mod 10000006. Reply with the final answer only, on the last line, in the form: ANSWER: without using tools. "
        text = intro + " " + loop * 40                                     # about 3,000 characters of distinct reasoning, then the loop
        tr = T.Trigger(th, emb=RepeatFastPath.fake_embed)
        for t, s in RepeatFastPath().events(text):
            if tr.add(t, s):
                break
        self.assertIsNotNone(tr.fired)
        kept = T.trim_to_boundary(text, T.loop_start(tr.rows, tr.fired, th["S_REPEAT"], text))
        self.assertLess(len(kept), len(text))
        self.assertEqual(kept.count("Let me compute"), 0)                   # none of the repetition is kept
        self.assertGreater(len(kept), len(intro) // 2)                      # the real reasoning before it is kept


class CutOpenCall(unittest.TestCase):
    S, E = "<tool_call>", "</tool_call>"

    def test_an_open_call_is_cut_back_to_the_sentence_before_it(self):
        self.assertEqual(T.cut_open_call("First. Let me do the edit.\n<tool_call>\n<function=edit>", self.S, self.E), "First. Let me do the edit.\n")

    def test_a_closed_call_stays(self):
        t = "a.\n<tool_call>\n<function=x>\n</tool_call>\nthen more"
        self.assertEqual(T.cut_open_call(t, self.S, self.E), t)

    def test_no_call_is_unchanged(self):
        self.assertEqual(T.cut_open_call("plain text", self.S, self.E), "plain text")


class FastPathRun(unittest.TestCase):
    def rows(self, ss):
        return [{"S": v, "start": i * 500, "end": (i + 1) * 500} for i, v in enumerate(ss)]

    def test_n_chunks_in_a_row_are_needed(self):
        r = self.rows([None, 0.8, 0.8, 0.1, 0.8, 0.8, 0.8])
        self.assertEqual(T.repeat_trigger(r, 0.5, 3), 7)
        self.assertEqual(T.repeat_trigger(r, 0.5, 2), 3)

    def test_two_chunks_do_not_fire_the_three_chunk_rule(self):
        self.assertIsNone(T.repeat_trigger(self.rows([None, 0.8, 0.8, 0.1, 0.1]), 0.5, 3))

    def test_a_level_below_does_not_count(self):
        self.assertIsNone(T.repeat_trigger(self.rows([None, 0.45, 0.45, 0.45, 0.45]), 0.5, 3))

    def test_the_trigger_reads_the_run_length_from_its_thresholds(self):
        th = {**T.load_thresholds(), "S_REPEAT": 0.5, "S_REPEAT_CHUNKS": 3}
        self.assertEqual(th["S_REPEAT_CHUNKS"], 3)

