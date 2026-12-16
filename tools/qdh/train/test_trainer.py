#!/usr/bin/env python3
"""Unit tests of the outcome trainer (no GPU, no 8095, no real ledger).

Run:  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" \
        /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/test_trainer.py
"""
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget as BG              # noqa: E402
import calibrate as CAL          # noqa: E402
import es as ESM                 # noqa: E402
import ledger as LG              # noqa: E402
import params as PR              # noqa: E402
import problems as PB            # noqa: E402
import results as RS             # noqa: E402
import rules as RU               # noqa: E402
import trainer as TR             # noqa: E402


def ans(x):
    return "ANSWER: %s\n" % x


class RewardTests(unittest.TestCase):
    def test_right_at_reference_is_one(self):
        r, lab = RU.question_reward("DONE", "stop", True, 1000, 1000)
        self.assertEqual((r, lab), (1.0, "right"))

    def test_right_shorter_is_rewarded(self):
        r, lab = RU.question_reward("DONE", "stop", True, 500, 1000)    # 1 + 0.5 * (1 - 0.5)
        self.assertAlmostEqual(r, 1.25)
        self.assertEqual(lab, "right")

    def test_right_longer_is_penalised(self):
        r, _ = RU.question_reward("DONE", "stop", True, 2000, 1000)     # 1 + 0.5 * (1 - 2) = 0.5
        self.assertAlmostEqual(r, 0.5)

    def test_length_term_is_clipped_at_minus_one(self):
        r, _ = RU.question_reward("DONE", "stop", True, 10000, 1000)    # clip(-9) = -1
        self.assertAlmostEqual(r, 0.5)
        r2, _ = RU.question_reward("DONE", "stop", True, 1000000, 1000)
        self.assertAlmostEqual(r2, 0.5)

    def test_wrong_is_minus_one(self):
        self.assertEqual(RU.question_reward("DONE", "stop", False, 1000, 1000), (-1.0, "wrong"))

    def test_short_wrong_is_never_rewarded(self):
        r, _ = RU.question_reward("DONE", "stop", False, 10, 1000)
        self.assertEqual(r, -1.0)

    def test_unfinished_is_minus_half_even_with_a_correct_text(self):
        self.assertEqual(RU.question_reward("DONE", "length", True, 12000, 1000), (-0.5, "unfinished"))
        self.assertEqual(RU.question_reward("TIMEOUT", None, True, 300, 1000), (-0.5, "unfinished"))

    def test_void_has_no_reward(self):
        self.assertEqual(RU.question_reward("ERROR", None, False, None, 1000), (None, "void"))
        self.assertEqual(RU.question_reward("NOT_RUN", None, False, None, 1000), (None, "void"))

    def test_no_reference_means_no_length_term(self):
        self.assertEqual(RU.question_reward("DONE", "stop", True, 5000, None)[0], 1.0)

    def test_answer_extraction_uses_the_last_tag(self):
        self.assertEqual(RU.extract_answer("ANSWER: 3\nmore\nANSWER: 41\n"), "41")
        self.assertIsNone(RU.extract_answer("no tag here"))

    def test_comparison_strips_commas_and_spaces_only(self):
        self.assertTrue(RU.is_correct(ans("1,283"), "1283"))
        self.assertTrue(RU.is_correct(ans("1 283"), "1283"))
        self.assertFalse(RU.is_correct(ans("**41**"), "41"))      # no other stripping (the rule proposes only)
        self.assertFalse(RU.is_correct("41", "41"))                # no tag: wrong
        self.assertFalse(RU.is_correct(ans("1000"), "959"))        # panel d133 as the host gave it

    def test_mean_is_none_when_void(self):
        self.assertIsNone(RU.mean_reward([{"reward": 1.0}, {"reward": None}]))
        self.assertAlmostEqual(RU.mean_reward([{"reward": 1.0}, {"reward": -1.0}]), 0.0)


class RemovalTests(unittest.TestCase):
    def pq(self, rewards):
        return [{"reward": r} for r in rewards]

    def test_below_baseline_is_removed(self):
        v, r = RU.verdict(self.pq([1.0, -1.0]), base_mean=0.5)
        self.assertEqual(v, "removed:below_baseline")
        self.assertAlmostEqual(r, 0.0)

    def test_equal_to_baseline_is_kept(self):
        v, _ = RU.verdict(self.pq([1.0, 0.0]), base_mean=0.5)
        self.assertEqual(v, "kept")

    def test_above_baseline_is_kept(self):
        v, r = RU.verdict(self.pq([1.25, 1.0]), base_mean=0.5)
        self.assertEqual(v, "kept")
        self.assertAlmostEqual(r, 1.125)

    def test_void_and_invalid(self):
        v, r = RU.verdict(self.pq([1.0, None]), base_mean=0.5)
        self.assertTrue(v.startswith("void:"))
        self.assertIsNone(r)
        v2, r2 = RU.verdict([], base_mean=0.5, invalid_reason="no pair is active")
        self.assertEqual(v2, "invalid:no pair is active")
        self.assertIsNone(r2)


class ParentTests(unittest.TestCase):
    def kept(self, n):
        return [{"trial": "t%d" % i, "u": [i / 10.0], "reward": float(i)} for i in range(n)]

    def test_top_quarter_of_kept(self):
        self.assertEqual(len(RU.select_parents(self.kept(8), 0.25)), 2)
        self.assertEqual(len(RU.select_parents(self.kept(3), 0.25)), 1)
        best = RU.select_parents(self.kept(8), 0.25)[0]
        self.assertEqual(best["trial"], "t7")

    def test_no_kept_and_no_elite_gives_no_parents(self):
        self.assertEqual(RU.select_parents([], 0.25), [])

    def test_elite_is_always_a_parent_and_not_duplicated(self):
        elite = {"trial": "t7", "u": [0.7], "reward": 7.0}
        ps = RU.select_parents(self.kept(8), 0.25, elite=elite)
        self.assertEqual([p["trial"] for p in ps].count("t7"), 1)
        only_elite = RU.select_parents([], 0.25, elite={"trial": "e", "u": [0.2], "reward": -3.0})
        self.assertEqual([p["trial"] for p in only_elite], ["e"])

    def test_rank_weights_sum_to_one_and_decrease(self):
        w = RU.rank_weights(4)
        self.assertAlmostEqual(sum(w), 1.0)
        self.assertTrue(all(w[i] > w[i + 1] for i in range(3)))
        self.assertEqual(RU.rank_weights(1), [1.0])


class ESTests(unittest.TestCase):
    def test_proposals_are_deterministic_and_paired(self):
        e1 = ESM.ES([0.5, 0.5], 0.2, 3, seed=7)
        e2 = ESM.ES([0.5, 0.5], 0.2, 3, seed=7)
        p1, p2 = e1.proposals(2), e2.proposals(2)
        self.assertEqual([p["u"] for p in p1], [p["u"] for p in p2])
        self.assertEqual(len(p1), 6)
        for j in range(3):
            plus, minus = p1[2 * j], p1[2 * j + 1]
            self.assertEqual(plus["delta"], minus["delta"])
            for k in range(2):
                self.assertAlmostEqual(plus["u"][k] + minus["u"][k], 1.0)   # symmetric about the mean (no clipping here)

    def test_sigma_decays_to_the_floor(self):
        e = ESM.ES([0.5], 0.4, 1, decay=0.5, sigma_min=0.05)
        self.assertAlmostEqual(e.sigma_at(0), 0.4)
        self.assertAlmostEqual(e.sigma_at(1), 0.2)
        self.assertAlmostEqual(e.sigma_at(20), 0.05)

    def test_update_is_the_recombination_and_no_parents_keep_the_mean(self):
        e = ESM.ES([0.0, 0.0], 0.1, 1)
        self.assertEqual(e.update([]), [0.0, 0.0])
        e.update([{"u": [0.8, 0.2], "reward": 1.0}])
        self.assertEqual(e.mean, [0.8, 0.2])
        e.update([{"u": [1.0, 0.0], "reward": 2.0}, {"u": [0.0, 1.0], "reward": 1.0}])
        self.assertTrue(0.5 < e.mean[0] < 1.0)                       # the better parent carries the larger weight
        self.assertTrue(math.isclose(e.mean[0] + e.mean[1], 1.0))

    def test_pair_differences(self):
        trials = [{"pair": 0, "sign": 1, "sigma": 0.5, "reward": 1.0},
                  {"pair": 0, "sign": -1, "sigma": 0.5, "reward": 0.0},
                  {"pair": 1, "sign": 1, "sigma": 0.5, "reward": None}]
        d = ESM.pair_differences(trials)
        self.assertEqual(list(d.keys()), [0])
        self.assertAlmostEqual(d[0], 1.0)


class ToyOptimisationTests(unittest.TestCase):
    """The trainer's rules (removal below the baseline, parents, elitism, recombination) on a known optimum."""

    def run_toy(self, noise, seed):
        target = [0.8, 0.2, 0.6]

        def f(u):
            return 1.0 - sum((a - b) ** 2 for a, b in zip(u, target)) * 4.0

        rng = random.Random(seed)
        e = ESM.ES([0.5, 0.5, 0.5], 0.3, 4, seed=seed, decay=0.9, sigma_min=0.02)
        base = f(e.mean)
        elite, best_seen = None, []
        for gen in range(60):
            trials = e.proposals(gen)
            kept = []
            for t in trials:
                r = f(t["u"]) + (rng.gauss(0, noise) if noise else 0.0)
                v = "kept" if r >= base else "removed"
                if v == "kept":
                    kept.append({"trial": t["trial"], "u": t["u"], "reward": r})
            elite_for = None if elite is None else {"trial": elite["trial"], "u": elite["u"], "reward": elite["reward"]}
            parents = RU.select_parents(kept, 0.25, elite_for)
            e.update(parents)
            top = max(kept, key=lambda k: k["reward"]) if kept else None
            if top is not None and (elite is None or top["reward"] > elite["reward"]):
                elite = dict(top)
            best_seen.append(None if elite is None else elite["reward"])
        return e, elite, best_seen

    def test_finds_the_known_optimum_without_noise(self):
        e, elite, seen = self.run_toy(noise=0.0, seed=3)
        self.assertIsNotNone(elite)
        for got, want in zip(elite["u"], [0.8, 0.2, 0.6]):
            self.assertLess(abs(got - want), 0.05)
        vals = [s for s in seen if s is not None]
        self.assertTrue(all(vals[i + 1] >= vals[i] for i in range(len(vals) - 1)), "elite reward must not decrease")

    def test_finds_the_optimum_with_noise(self):
        e, elite, _ = self.run_toy(noise=0.01, seed=5)
        self.assertIsNotNone(elite)
        for got, want in zip(elite["u"], [0.8, 0.2, 0.6]):
            self.assertLess(abs(got - want), 0.15)


class ProblemTests(unittest.TestCase):
    def test_generators_are_deterministic_and_correct(self):
        p1 = PB.make_item("divisor_product", 3000, "x", "test")
        p2 = PB.make_item("divisor_product", 3000, "x", "test")
        self.assertEqual(p1, p2)
        # the product of divisors, brute force
        n = int(p1["prompt"].split("divisors of ")[1].split("?")[0])
        prod = 1
        for d in range(1, n + 1):
            if n % d == 0:
                prod *= d
        self.assertEqual(int(p1["answer"]), prod)

    def test_digit_sum_and_bits_and_modpow_and_lcg(self):
        it = PB.make_item("digit_sum_pow", 1005, "x", "train")
        base, nexp = it["prompt"].split("of the decimal digits of ")[1].split("?")[0].split(" to the power ")
        self.assertEqual(int(it["answer"]), sum(int(c) for c in str(int(base) ** int(nexp))))
        it = PB.make_item("bit_count_pow", 1004, "x", "train")
        base, nexp = it["prompt"].split("representation of ")[1].split("?")[0].split(" to the power ")
        self.assertEqual(int(it["answer"]), bin(int(base) ** int(nexp)).count("1"))
        it = PB.make_item("modpow", 1003, "x", "train")
        a = int(it["prompt"].split("What is ")[1].split(" to the power")[0])
        k = int(it["prompt"].split("10^")[1].split(" modulo")[0])
        m = int(it["prompt"].split("modulo ")[1].split("?")[0])
        self.assertEqual(int(it["answer"]), pow(a, 10 ** k, m))
        it = PB.make_item("lcg_parity", 1002, "x", "train")
        x0 = int(it["prompt"].split("x0 = ")[1].split(" ")[0])
        a = int(it["prompt"].split("= (")[1].split(" ")[0])
        m = int(it["prompt"].split("mod ")[1].split(" ")[0])
        n = int(it["prompt"].split("x1, x2, ..., x")[1].split(" ")[0])
        x, even = x0, 0
        for _ in range(n):
            x = (a * x) % m
            even += 1 if x % 2 == 0 else 0
        self.assertEqual(int(it["answer"]), even)

    def test_panel_answers_match_python(self):
        panel = PB.load_panel()
        self.assertEqual(panel["d089"]["answer"], str(math.prod(d for d in range(1, 361) if 360 % d == 0)))
        self.assertEqual(panel["d133"]["answer"], "959")
        self.assertEqual(panel["d091"]["answer"], str(pow(3, 10 ** 18, 1000007)))

    def test_splits_are_disjoint_and_test_has_the_panel_five(self):
        train = PB.make_train(8)
        test = PB.make_test(8)
        vals = [PB.make_val_block(b, 8) for b in range(3)]
        self.assertTrue(PB.check_disjoint(train, vals, test))
        ids = [q["id"] for q in test]
        for pid in PB.PANEL_HARD5:
            self.assertIn(pid, ids)
        self.assertNotIn("d089", ids)
        self.assertTrue(all(q["family"] == "divisor_product" for q in test if q["id"].startswith("te_")))
        for q in train:
            self.assertNotIn(q["id"], ids)

    def test_overlap_is_refused(self):
        train = PB.make_train(4)
        with self.assertRaises(ValueError):
            PB.check_disjoint(train, [train[:2]], PB.make_test(2))

    def test_calibration_reads_the_existing_results(self):
        d = tempfile.mkdtemp()
        try:
            doc = {"arm": "off", "per_question_s": 600.0, "max_tokens": 200000,
                   "questions": [{"id": "d133", "status": "DONE", "finish_reason": "stop", "content": ans("959"),
                                  "completion_tokens": 100, "wall_s": 50.0},
                                 {"id": "d083", "status": "DONE", "finish_reason": "stop", "content": ans("40"),
                                  "completion_tokens": 100, "wall_s": 800.0}]}
            json.dump(doc, open(os.path.join(d, "res_off.json"), "w"))
            panel = PB.load_panel()
            rows, _ = CAL.scan([d], panel)
            tab = CAL.table(rows)
            self.assertEqual(tab["lcg_parity"]["solved_10min"], 1)
            self.assertEqual(tab["bit_count_pow"]["solved_10min"], 0)     # wrong answer and over the limit
        finally:
            shutil.rmtree(d)


class SpecTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.w = PR.SpecWriter(os.path.join(self.d, "specs"))

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_spec_round_trips_through_the_reference_reader(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        path = self.w.spec_for(phys, "t0")
        import row_specs
        rows = row_specs.parse_spec_v3(open(path).read())
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["pick"], "router")
        self.assertEqual(rows[0]["weight"], "0.1")

    def test_one_active_pair_gives_one_row(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        for k in phys:
            if k.startswith("pair_") and k != "pair_a00_b00":
                phys[k] = False
        path = self.w.spec_for(phys, "t1")
        self.assertEqual(open(path).read().count("host_layer"), 1)

    def test_no_active_pair_is_refused(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        for k in phys:
            if k.startswith("pair_"):
                phys[k] = False
        with self.assertRaises(PR.InvalidSpec):
            self.w.spec_for(phys, "t2")

    def test_pending_and_unknown_keys_are_refused(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        phys["gate_t_on"] = 0.5          # the old pending name: no such key now, so it is refused
        with self.assertRaises(PR.UnknownKey):
            self.w.spec_for(phys, "t3")
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        phys["made_up"] = 1
        with self.assertRaises(PR.UnknownKey):
            self.w.spec_for(phys, "t4")

    def test_unit_mapping_round_trips(self):
        u = [0.3, 0.5, 0.9, 0.2, 0.8] + [0.9, 0.1, 0.6, 0.4, 0.7] + [0.5, 0.3, 0.4, 0.6, 0.9, 0.7]
        phys = self.w.phys_from_unit(u)
        self.assertEqual(phys["topk"], int(round(1 + 0.5 * 7)))
        self.assertTrue(64 <= phys["pool_ram_mib"] <= 4096)
        back = self.w.unit_from_phys(phys)
        self.assertEqual(self.w.phys_from_unit(back), phys)

    def test_gate_is_in_every_pool_row_with_the_notes_defaults(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        self.assertTrue(phys["gate_enabled"])
        path = self.w.spec_for(phys, "gate0")
        text = open(path).read()
        self.assertEqual(text.count("gate entropy on 2.5 off 1.5 ema 0.5 dwell 4 warm 8"), 5)
        import row_specs
        for row in row_specs.parse_spec_v3(text):
            self.assertIn("gate", row)
            self.assertEqual(row_specs.parse_gate_value(row["gate"])["off"], 1.5)

    def test_gate_off_has_no_gate_line(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        phys["gate_enabled"] = False
        self.assertNotIn("gate ", self.w.spec_text(phys))

    def test_off_threshold_is_below_on_for_every_gap(self):
        for f in (0.1, 0.5, 0.9):
            phys = self.w.phys_from_unit(self.w.defaults_unit())
            phys["gate_on"], phys["gate_gap_frac"] = 4.0, f
            on, off, _a, _d, _w = PR.gate_thresholds(phys)
            self.assertTrue(0.0 < off < on)
            self.assertAlmostEqual(on - off, f * on)
            self.assertIn("off %s" % repr(round(off, 4)), self.w.spec_text(phys))

    def test_gate_ranges_are_refused_when_the_engine_refuses(self):
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        phys["gate_ema"] = 0.0
        with self.assertRaises(PR.InvalidSpec):
            self.w.spec_for(phys, "bad_ema")
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        phys["gate_dwell"] = -1
        with self.assertRaises(PR.InvalidSpec):
            self.w.spec_for(phys, "bad_dwell")

    def test_logfloat_mapping_round_trips(self):
        g = [p for p in self.w.params if p.name == "gate_on"][0]
        self.assertAlmostEqual(g.from_unit(g.to_unit(2.5)), 2.5, places=3)
        self.assertAlmostEqual(g.from_unit(0.0), 0.5, places=3)
        self.assertAlmostEqual(g.from_unit(1.0), 6.0, places=3)

    def test_gate_keys_are_live_not_pending(self):
        self.assertEqual(PR.PENDING_KEYS, [])
        phys = self.w.phys_from_unit(self.w.defaults_unit())
        self.assertIn("gate_on", phys)


class SizeAdviceTests(unittest.TestCase):
    def test_advice_bands(self):
        self.assertEqual(CAL.advice(5000), "in band")
        self.assertTrue(CAL.advice(20000).startswith("too big"))
        self.assertTrue(CAL.advice(1000).startswith("too small"))
        self.assertTrue(CAL.advice(None).startswith("no finished"))

    def test_probe_reader_uses_the_probe_answers(self):
        d = tempfile.mkdtemp()
        try:
            pf = PB.write_jsonl(PB.make_probe_all(1), os.path.join(d, "probe.jsonl"))
            items = PB.read_jsonl(pf)
            qs = []
            for it in items:
                right = it["family"] != "lcg_parity"
                tok = {"tiny": 1500, "cheap": 5000, "big": 9000}[it["level"]]
                qs.append({"id": it["id"], "status": "DONE", "finish_reason": "stop", "completion_tokens": tok,
                           "content": ans(it["answer"] if right else "0")})
            with open(os.path.join(d, "res_p.json"), "w") as fo:
                json.dump({"questions": qs}, fo)
            tab = CAL.probe_scan([d], pf)
            self.assertEqual(tab["cheap/lcg_parity"]["right"], 0)
            self.assertEqual(tab["tiny/modpow"]["right"], 1)
            self.assertEqual(tab["cheap/modpow"]["advice"], "in band")   # 5000 tokens is inside the 3K-10K band
            self.assertTrue(tab["tiny/modpow"]["advice"].startswith("too small"))
            rep = CAL.probe_report([d], pf, 180.0, 8.0, 6, 180.0)
            self.assertEqual(rep["recommended"], "cheap")
            self.assertIn("cheap", rep["estimates"])
            self.assertGreater(rep["estimates"]["cheap"]["trials"], 0)
        finally:
            shutil.rmtree(d)

    def test_probe_sets_have_three_sizes_and_distinct_ids(self):
        items = PB.make_probe_all(2)
        self.assertEqual(len(items), 30)
        self.assertEqual(len({q["id"] for q in items}), 30)
        self.assertEqual({q["level"] for q in items}, {"tiny", "cheap", "big"})

    def test_sizes_are_ordered(self):
        for fam in PB.TRAIN_FAMILIES:
            lens = [len(PB.make_item(fam, 4100, "x", "train", lev)["answer"]) for lev in ("tiny", "cheap", "big", "hard")]
            self.assertLessEqual(lens[0], lens[1] + 2)
            self.assertLessEqual(lens[1], lens[3])

    def test_recommend_prefers_the_in_band_level(self):
        self.assertEqual(CAL.recommend({"tiny": 1500.0, "cheap": 5000.0, "big": 12000.0}), ("cheap", 5000.0))
        self.assertEqual(CAL.recommend({"tiny": 1500.0, "cheap": 2000.0, "big": 12000.0})[0], "cheap")  # none in band: nearest the middle
        self.assertEqual(CAL.recommend({"tiny": None, "cheap": None}), (None, None))


class CheapLevelTests(unittest.TestCase):
    def test_cheap_answers_are_exact(self):
        it = PB.make_item("divisor_product", 4001, "x", "train", "cheap")
        n = int(it["prompt"].split("divisors of ")[1].split("?")[0])
        self.assertLessEqual(n, 2000)
        self.assertEqual(int(it["answer"]), math.prod(d for d in range(1, n + 1) if n % d == 0))
        it = PB.make_item("lcg_parity", 4002, "x", "train", "cheap")
        x0 = int(it["prompt"].split("x0 = ")[1].split(" ")[0])
        a = int(it["prompt"].split("= (")[1].split(" ")[0])
        m = int(it["prompt"].split("mod ")[1].split(" ")[0])
        n = int(it["prompt"].split("x1, x2, ..., x")[1].split(" ")[0])
        self.assertLessEqual(n, 200)
        x, even = x0, 0
        for _ in range(n):
            x = (a * x) % m
            even += 1 if x % 2 == 0 else 0
        self.assertEqual(int(it["answer"]), even)
        it = PB.make_item("modpow", 4003, "x", "train", "cheap")
        k = int(it["prompt"].split("10^")[1].split(" modulo")[0])
        self.assertLessEqual(k, 6)

    def test_cheap_items_are_smaller_than_hard_and_labelled(self):
        for fam in PB.TRAIN_FAMILIES:
            c = PB.make_item(fam, 4010, "c", "train", "cheap")
            h = PB.make_item(fam, 4010, "h", "train", "hard")
            self.assertEqual(c["level"], "cheap")
            self.assertEqual(h["level"], "hard")
            self.assertLessEqual(len(c["answer"]), len(h["answer"]) + 2)

    def test_default_level_is_hard_and_probe_has_all_families(self):
        self.assertEqual(PB.make_item("modpow", 1003, "x", "train")["level"], "hard")
        probe = PB.make_probe(2)
        self.assertEqual(len(probe), 2 * len(PB.TRAIN_FAMILIES))
        self.assertTrue(all(q["level"] == "cheap" for q in probe))

    def test_question_cap_range_and_level_choice(self):
        d = tempfile.mkdtemp()
        try:
            args = TR.build_args(["run", "--runner", "fake", "--run-dir", d, "--ledger", os.path.join(d, "l.jsonl"),
                                  "--question-cap-s", "180"])
            tr = TR.Trainer(args, TrainerTests.ToyRunner(), LG.Ledger(args.ledger), PR.SpecWriter(os.path.join(d, "s")))
            self.assertEqual(tr.level, "mix")                       # the default K=6 mix at cap 180
            self.assertEqual([q["level"] for q in tr.train], [lev for _f, lev in PB.DEFAULT_MIX_K6])
            self.assertEqual([q["family"] for q in tr.train], [f for f, _l in PB.DEFAULT_MIX_K6])
            args2 = TR.build_args(["run", "--runner", "fake", "--run-dir", d, "--ledger", os.path.join(d, "l.jsonl")])
            tr2 = TR.Trainer(args2, TrainerTests.ToyRunner(), LG.Ledger(args2.ledger), PR.SpecWriter(os.path.join(d, "s")))
            self.assertEqual(tr2.level, "hard")
            self.assertEqual(args2.question_cap_s, 600.0)
            args3 = TR.build_args(["run", "--runner", "fake", "--run-dir", d, "--ledger", os.path.join(d, "l.jsonl"),
                                   "--question-cap-s", "100"])
            with self.assertRaises(SystemExit):
                TR.Trainer(args3, TrainerTests.ToyRunner(), LG.Ledger(args3.ledger), PR.SpecWriter(os.path.join(d, "s")))
        finally:
            shutil.rmtree(d)


class MixTests(unittest.TestCase):
    def test_default_mix_is_the_probe_choice(self):
        self.assertEqual(len(PB.DEFAULT_MIX_K6), 6)
        self.assertEqual(PB.DEFAULT_MIX_K6[0], ("lcg_parity", "tiny"))
        self.assertEqual(PB.DEFAULT_MIX_K6[3], ("bit_count_pow", "big"))

    def test_parse_mix_and_refusals(self):
        self.assertEqual(PB.parse_mix("lcg_parity:tiny, modpow:cheap"), (("lcg_parity", "tiny"), ("modpow", "cheap")))
        for bad in ("lcg_parity", "divisor_product:cheap", "modpow:huge", ""):
            with self.assertRaises(ValueError):
                PB.parse_mix(bad)

    def test_mix_sets_each_question_family_and_level(self):
        train = PB.make_train(6, "hard", PB.DEFAULT_MIX_K6)
        self.assertEqual([(q["family"], q["level"]) for q in train], list(PB.DEFAULT_MIX_K6))
        self.assertEqual(len({q["id"] for q in train}), 6)
        val = PB.make_val_block(1, 6, "hard", PB.DEFAULT_MIX_K6)
        self.assertEqual([(q["family"], q["level"]) for q in val], list(PB.DEFAULT_MIX_K6))
        self.assertTrue(all(a["prompt"] != b["prompt"] for a in train for b in val))
        with self.assertRaises(ValueError):
            PB.make_train(5, "hard", PB.DEFAULT_MIX_K6)

    def test_trainer_mix_resolution(self):
        d = tempfile.mkdtemp()
        try:
            base = ["run", "--runner", "fake", "--run-dir", d, "--ledger", os.path.join(d, "l.jsonl")]
            self.assertEqual(TR.resolve_mix(TR.build_args(base + ["--question-cap-s", "180"])), PB.DEFAULT_MIX_K6)
            self.assertIsNone(TR.resolve_mix(TR.build_args(base)))                       # cap 600: no default mix
            self.assertIsNone(TR.resolve_mix(TR.build_args(base + ["--question-cap-s", "180", "--level", "cheap"])))
            m = TR.resolve_mix(TR.build_args(base + ["--train-mix", "modpow:cheap,modpow:cheap", "--train-k", "2"]))
            self.assertEqual(m, (("modpow", "cheap"), ("modpow", "cheap")))
            with self.assertRaises(SystemExit):
                TR.resolve_mix(TR.build_args(base + ["--train-mix", "modpow:cheap", "--train-k", "6"]))
        finally:
            shutil.rmtree(d)


class BudgetTests(unittest.TestCase):
    def test_cheap_options_buy_at_least_30_trials_at_the_assumed_tokens(self):
        est = BG.estimate(8, 6, 180, 5000)
        self.assertEqual(est["question_s"], 45.5)
        self.assertGreaterEqual(est["trials"], 30)
        self.assertEqual(est["generations"], est["trials"] // 4)

    def test_hard_questions_at_the_full_cap_buy_few_trials(self):
        est = BG.estimate(8, 6, 600, 27000)
        self.assertLess(est["trials"], 12)

    def test_token_threshold_for_30_trials(self):
        t = BG.max_tokens_for(30, 8, 6, 180)
        self.assertTrue(6500 < t < 7700, t)
        self.assertGreaterEqual(BG.estimate(8, 6, 180, t * 0.99)["trials"], 30)
        self.assertLess(BG.estimate(8, 6, 180, t * 1.01)["trials"], 30)

    def test_question_seconds_are_capped(self):
        self.assertEqual(BG.question_seconds(1000000, 180), 180.0)
        self.assertAlmostEqual(BG.question_seconds(1100, 600), 10.0)


class CommandTests(unittest.TestCase):
    def test_gate_session_runs_questions_at_the_cap_and_the_arm_total(self):
        g = TR.GateRunner("/tmp/run", "/tmp/tree", 200000)
        cmd, cap = g.command("t1", "/tmp/x.spec", "/tmp/q.jsonl", 6, 180.0)
        self.assertEqual(cmd[-1], "1080.0")          # the arm: 6 x 180 s
        self.assertEqual(cmd[-2], "180.0")           # the per-question cap
        self.assertEqual(cmd[-3], "200000")
        self.assertEqual(cap, 1080.0 + TR.OVERHEAD_S)

    def test_test_split_runs_at_600_seconds(self):
        d = tempfile.mkdtemp()
        try:
            args = TR.build_args(["run", "--runner", "fake", "--run-dir", d, "--ledger", os.path.join(d, "l.jsonl"),
                                  "--question-cap-s", "180", "--lam-pairs", "2", "--max-gens", "1", "--max-trials", "4",
                                  "--allow-off-calibration", "--calib-lo", "0", "--calib-hi", "1"])
            runner = TrainerTests.ToyRunner()
            tr = TR.Trainer(args, runner, LG.Ledger(args.ledger), PR.SpecWriter(os.path.join(d, "specs")))
            tr.run()
            self.assertEqual(runner.caps["base_train_r0"], 180.0)
            self.assertEqual(runner.caps["base_test_r0"], 600.0)
            test_caps = [v for k, v in runner.caps.items() if "test" in k]
            self.assertTrue(test_caps and all(v == 600.0 for v in test_caps), runner.caps)
        finally:
            shutil.rmtree(d)

    def test_estimate_command_prints_json(self):
        self.assertEqual(TR.main(["estimate", "--hours", "8", "--train-k", "6", "--question-cap-s", "180",
                                  "--tokens", "5000"]), 0)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.path = os.path.join(self.d, "ledger.jsonl")

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_append_read_and_torn_line(self):
        L = LG.Ledger(self.path)
        L.append({"kind": "x", "a": 1})
        with open(self.path, "a") as f:
            f.write('{"kind": "tor')            # a kill during a write
        recs = LG.Ledger(self.path).read()
        self.assertEqual(len(recs), 1)
        L2 = LG.Ledger(self.path)
        L2.read()
        self.assertEqual(L2.skipped, 1)


class TrainerTests(unittest.TestCase):
    """The whole loop on a toy runner (no subprocess): the runner writes the result file itself."""

    class ToyRunner:
        kind = "toy"

        def __init__(self, target_w=0.3):
            self.calls = []
            self.caps = {}
            self.target_w = target_w

        def acquire(self, wait):
            pass

        def release(self):
            pass

        def end(self):
            pass

        def run(self, tag, spec, qfile, n, out, cap_s=600.0):
            self.calls.append(tag)
            self.caps[tag] = cap_s
            os.makedirs(out, exist_ok=True)
            w = None
            if spec:
                with open(spec) as fs:
                    for line in fs:
                        if line.strip().startswith("weight "):
                            w = float(line.split()[1])
                            break
                w = 0.1 if w is None else w
            with open(qfile) as fq:
                items = [json.loads(l) for l in fq if l.strip()]
            rows = []
            for it in items:
                h = int(hashlib.sha256(("%s|%s" % (tag, it["id"])).encode()).hexdigest()[:8], 16) / 2.0 ** 32
                p = 0.5 if w is None else 0.45 + 0.4 * math.exp(-((w - self.target_w) / 0.15) ** 2)
                right = h < p
                toks = 12000 + int(h * 8000)
                rows.append({"id": it["id"], "status": "DONE", "finish_reason": "stop", "completion_tokens": toks,
                             "content": ans(it["answer"] if right else "wrong"), "wall_s": 60.0})
            with open(os.path.join(out, "res.json"), "w") as fo:
                json.dump({"questions": rows}, fo)
            return 60.0

    def make_args(self, run_dir, ledger, extra=()):
        return TR.build_args(["run", "--runner", "fake", "--run-dir", run_dir, "--ledger", ledger,
                              "--lam-pairs", "2", "--max-gens", "3", "--max-trials", "50",
                              "--allow-off-calibration", "--calib-lo", "0", "--calib-hi", "1"] + list(extra))

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.run_dir = os.path.join(self.d, "run")
        self.ledger = os.path.join(self.d, "ledger.jsonl")

    def tearDown(self):
        shutil.rmtree(self.d)

    def trainer(self, runner, args):
        w = PR.SpecWriter(os.path.join(args.run_dir, "specs"))
        return TR.Trainer(args, runner, LG.Ledger(args.ledger), w)

    def test_loop_writes_the_expected_records_and_test_once(self):
        args = self.make_args(self.run_dir, self.ledger)
        runner = self.ToyRunner()
        state = self.trainer(runner, args).run()
        kinds = [r["kind"] for r in LG.Ledger(self.ledger).read()]
        self.assertEqual(kinds.count("baseline"), 3 + kinds.count("check"))   # train, val block 0, one per check, test
        self.assertGreaterEqual(kinds.count("trial"), 4)
        self.assertEqual(kinds.count("gen"), 3)
        blocks = [r["block"] for r in LG.Ledger(self.ledger).read() if r["kind"] == "check"]
        self.assertEqual(blocks, list(range(1, len(blocks) + 1)), "every check uses its own fresh block (0 is the baseline)")
        self.assertEqual(kinds.count("test"), 1)
        self.assertEqual(kinds.count("run"), 1)
        for r in LG.Ledger(self.ledger).read():
            if r["kind"] == "trial":
                self.assertIn(r["verdict"].split(":")[0], ("kept", "removed", "void", "invalid"))
                if r["verdict"] == "removed:below_baseline":
                    self.assertLess(r["reward"], r["base_mean"])

    def test_void_question_is_retried_once_then_scored(self):
        class FlakyRunner(TrainerTests.ToyRunner):
            def __init__(self):
                super().__init__()
                self.seen = {}

            def run(self, tag, spec, qfile, n, out, cap_s=600.0):
                wall = super().run(tag, spec, qfile, n, out, cap_s)
                self.seen[tag] = self.seen.get(tag, 0) + 1
                if self.seen[tag] == 1 and tag == "g000_p00_plus":     # the first attempt of ONE trial loses one question
                    p = os.path.join(out, "res.json")
                    doc = json.load(open(p))
                    doc["questions"][0]["status"] = "ERROR"
                    json.dump(doc, open(p, "w"))
                return wall

        args = self.make_args(self.run_dir, self.ledger, extra=["--no-test", "--max-gens", "1"])
        runner = FlakyRunner()
        self.trainer(runner, args).run()
        trials = [r for r in LG.Ledger(self.ledger).read() if r["kind"] == "trial" and r["gen"] == 0]
        retried = [r for r in trials if r.get("retried")]
        self.assertTrue(retried, "the void trial must be re-run once")
        self.assertEqual(len(trials), 4)
        self.assertFalse(any(r["verdict"].startswith("void") for r in trials), [r["verdict"] for r in trials])
        self.assertEqual([r["trial"] for r in retried], ["g000_p00_plus"])
        self.assertIn("g000_p00_plus_retry", runner.calls)

    def test_resume_continues_without_repeating_trials(self):
        args = self.make_args(self.run_dir, self.ledger, extra=["--no-test"])
        r1 = self.ToyRunner()
        self.trainer(r1, args).run()
        n1 = len(r1.calls)
        args2 = self.make_args(self.run_dir, self.ledger, extra=["--no-test"])
        r2 = self.ToyRunner()
        self.trainer(r2, args2).run()
        self.assertEqual(r2.calls, [], "a finished run must not run anything again")
        self.assertGreater(n1, 0)

    def test_stop_file_stops_before_any_trial_and_no_test(self):
        os.makedirs(self.run_dir, exist_ok=True)
        open(os.path.join(self.run_dir, "STOP"), "w").close()
        args = self.make_args(self.run_dir, self.ledger)
        runner = self.ToyRunner()
        self.trainer(runner, args).run()
        kinds = [r["kind"] for r in LG.Ledger(self.ledger).read()]
        self.assertNotIn("test", kinds)
        self.assertEqual(kinds.count("trial"), 0)

    def test_budget_stops_the_loop(self):
        args = self.make_args(self.run_dir, self.ledger, extra=["--time-budget-hours", "0.01", "--no-test"])
        runner = self.ToyRunner()
        self.trainer(runner, args).run()
        self.assertLess(len(runner.calls), 3 * 4)

    def test_calibration_refusal_runs_no_trial(self):
        args = TR.build_args(["run", "--runner", "fake", "--run-dir", self.run_dir, "--ledger", self.ledger,
                              "--calib-lo", "0.99", "--calib-hi", "1.0"])
        runner = self.ToyRunner()
        self.trainer(runner, args).run()
        self.assertFalse(any(t.startswith("g") for t in runner.calls))

    def test_fake_server_end_to_end_for_two_questions(self):
        """The stub engine and the real streaming client (unbounded_ask.py), one trial of two questions."""
        qdir = os.path.join(self.d, "q")
        qfile = PB.write_jsonl(PB.make_train(2), os.path.join(qdir, "q.jsonl"))
        runner = TR.FakeRunner(self.run_dir, 200000, "7", 0.00001)
        out = os.path.join(self.d, "out")
        runner.run("fake_probe", "none", qfile, 2, out, 60.0)
        rows = RS.load_rows(os.path.join(out, "res.json"))
        self.assertEqual(sorted(rows), ["tr00", "tr01"])
        self.assertTrue(all(r["status"] == "DONE" and r["finish_reason"] == "stop" for r in rows.values()))
        self.assertTrue(all(r["content"].startswith("Working done.") for r in rows.values()))


class CliTests(unittest.TestCase):
    def test_fake_runner_refuses_the_real_ledger(self):
        with self.assertRaises(SystemExit):
            TR.main(["run", "--runner", "fake", "--run-dir", "/tmp/x", "--ledger", TR.DEFAULT_LEDGER])

    def test_gate_runner_needs_confirmation(self):
        with self.assertRaises(SystemExit):
            TR.main(["run", "--runner", "gate", "--run-dir", "/tmp/x", "--ledger", "/tmp/x.jsonl", "--tree", "/x"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
