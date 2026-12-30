#!/usr/bin/env python3
"""Tests for the spec v3 writer and reader in tools/qdh/gate/row_specs.py (parse / round-trip, v2 compatibility, error cases).

Reads no map file and no pack: the writer only names the files, the reader is a reference for the engine's load_spec_rows.
Run:  CUDA_VISIBLE_DEVICES="" /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/test_row_specs_v3.py
"""
import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("row_specs", os.path.join(HERE, "gate", "row_specs.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

# the v2 text the existing writer produces (spec_c: router, and spec_a: fixed), written without touching any file
V2_ROUTER = rs.spec("(c) router top 4 of QFN resident 32, renorm 1, weight 1", 0, 0, 1, rs.AB, rs.DONOR_PACK, rs.DONOR_GGUF,
                    router=True, profile=rs.DONOR_PROFILE, native=rs.DONOR_NATIVE)
V2_FIXED = rs.spec("(a) fixed, QFN donor expert 37, weight 0", 0, 0, 0, rs.AB, rs.DONOR_PACK, rs.DONOR_GGUF, router=False,
                   native=rs.DONOR_NATIVE)


def content_lines(text):
    """The non-comment, non-empty lines of a text, stripped (what the reader keeps as keys)."""
    out = []
    for raw in text.splitlines():
        t = raw.strip()
        if t and not t.startswith("#"):
            out.append(t)
    return out


class TestV2Compatibility(unittest.TestCase):
    def test_v2_router_is_one_row_with_its_own_keys(self):
        rows = rs.parse_spec_v3(V2_ROUTER)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["donor_top_n"], "4")
        self.assertEqual(rows[0]["donor_resident"], "32")
        self.assertNotIn("pick", rows[0])
        self.assertNotIn("pool_ram_mib", rows[0])

    def test_v2_fixed_is_one_row(self):
        rows = rs.parse_spec_v3(V2_FIXED)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["donor_expert"], str(rs.EXPERT))

    def test_v2_round_trip_is_byte_for_byte_the_same_key_lines(self):
        # a v2 text has no `row` line, so the dump of its one row is its own key lines, in order
        for text in (V2_ROUTER, V2_FIXED):
            rows = rs.parse_spec_v3(text)
            self.assertEqual(rs.dump_rows_v3(rows).splitlines(), content_lines(text))

    def test_v2_text_is_not_split(self):
        self.assertEqual(len(rs.parse_spec_v3(V2_FIXED)), 1)
        self.assertNotIn("row", content_lines(V2_FIXED))


class TestPoolWriter(unittest.TestCase):
    def setUp(self):
        self.text = rs.pool_spec_v3("donor pool test")
        self.rows = rs.parse_spec_v3(self.text)

    def test_five_rows_on_the_fitted_pairs(self):
        self.assertEqual([int(r["host_layer"]) for r in self.rows], [0, 1, 2, 4, 14])
        self.assertEqual([int(r["donor_layer"]) for r in self.rows], [0, 1, 2, 5, 22])
        self.assertEqual(self.text.splitlines().count("row"), 4)

    def test_every_row_is_a_pool_row_with_the_defaults(self):
        for r in self.rows:
            self.assertEqual(r["pick"], "router")
            self.assertEqual(r["topk"], "1")
            self.assertEqual(r["pool_ram_mib"], "512")
            self.assertEqual(r["weight"], "0.1")
            self.assertNotIn("scale", r)     # unit weights by default
            self.assertNotIn("min_prob", r)  # never skipped by default
            for k in ("donor_expert", "donor_top_n", "donor_experts", "donor_resident", "donor_profile"):
                self.assertNotIn(k, r)

    def test_map_files_are_the_named_ones(self):
        r = self.rows[3]   # host 4, donor 5
        self.assertTrue(r["fwd_W"].endswith("a04_b05_fwd_W.npy"), r["fwd_W"])
        self.assertTrue(r["bwd_out_mean"].endswith("a04_b05_bwd_out_mean.npy"), r["bwd_out_mean"])
        self.assertEqual(rs.POOL_PAIRS[4], (14, 22, "a14_b22"))

    def test_options_reach_every_row(self):
        text = rs.pool_spec_v3("t", weight=0.25, topk=2, pool_ram_mib=256, min_prob=0.4, scale=True)
        for r in rs.parse_spec_v3(text):
            self.assertEqual((r["weight"], r["topk"], r["pool_ram_mib"], r["min_prob"], r["scale"]),
                             ("0.25", "2", "256", "0.4", "router"))

    def test_round_trip(self):
        again = rs.parse_spec_v3(rs.dump_rows_v3(self.rows))
        self.assertEqual(again, self.rows)
        self.assertEqual(rs.dump_rows_v3(rs.parse_spec_v3(rs.dump_rows_v3(self.rows))), rs.dump_rows_v3(self.rows))

    def test_one_pair_has_no_row_line(self):
        text = rs.pool_spec_v3("one", pairs=[(0, 0, "a00_b00")])
        self.assertNotIn("row", content_lines(text))
        self.assertEqual(len(rs.parse_spec_v3(text)), 1)


class TestErrors(unittest.TestCase):
    def assertRefused(self, text, fragment=""):
        with self.assertRaises(ValueError) as cm:
            rs.parse_spec_v3(text)
        if fragment:
            self.assertIn(fragment, str(cm.exception))

    def base_pool_block(self, extra=()):
        return "\n".join(["host_layer 0", "donor_layer 0", "pick router", "topk 1", "weight 0.1", "donor_pack /p",
                          "fwd_W a", "fwd_in_mean b", "fwd_out_mean c", "bwd_W d", "bwd_in_mean e", "bwd_out_mean f"] + list(extra)) + "\n"

    def test_base_pool_block_is_valid(self):
        self.assertEqual(len(rs.parse_spec_v3(self.base_pool_block())), 1)

    def test_two_rows_on_one_host_layer(self):
        self.assertRefused(self.base_pool_block() + "row\n" + self.base_pool_block(), "host layer 0")

    def test_unknown_key(self):
        self.assertRefused(self.base_pool_block(["frobnicate 3"]), "unknown spec key")

    def test_repeated_key(self):
        self.assertRefused(self.base_pool_block(["topk 2"]), "given twice")

    def test_empty_value(self):
        self.assertRefused("host_layer\n", "no value")

    def test_missing_required_key(self):
        text = self.base_pool_block().replace("bwd_out_mean f\n", "")
        self.assertRefused(text, "bwd_out_mean")

    def test_bad_pick_word(self):
        self.assertRefused(self.base_pool_block().replace("pick router", "pick sometimes"), "fixed or router")

    def test_pool_key_in_a_v2_row(self):
        text = self.base_pool_block().replace("pick router", "donor_expert 37")
        self.assertRefused(text, "pool key")

    def test_v2_router_key_in_a_pool_row(self):
        self.assertRefused(self.base_pool_block(["donor_top_n 4"]), "not the v2 key")

    def test_topk_zero(self):
        self.assertRefused(self.base_pool_block().replace("topk 1", "topk 0"), "topk")

    def test_min_prob_out_of_range(self):
        self.assertRefused(self.base_pool_block(["min_prob 1.5"]), "min_prob")

    def test_pool_ram_mib_zero(self):
        self.assertRefused(self.base_pool_block(["pool_ram_mib 0"]), "pool_ram_mib")

    def test_pool_cache_is_gone(self):
        self.assertRefused(self.base_pool_block(["pool_cache 64"]), "unknown spec key")

    def test_scale_with_another_word(self):
        self.assertRefused(self.base_pool_block(["scale unit"]), "scale takes")

    def test_weight_out_of_range(self):
        self.assertRefused(self.base_pool_block().replace("weight 0.1", "weight 2"), "weight")

    def test_empty_file_has_no_host_layer(self):
        self.assertRefused("", "host_layer")

    def test_an_empty_block_between_row_lines_is_refused(self):
        self.assertRefused(self.base_pool_block() + "row\n", "host_layer")



class TestGateValue(unittest.TestCase):
    """The `gate` key: the writer (gate_value) and the reader (parse_gate_value, the rules of row.cpp parse_gate)."""

    def test_defaults_are_written_in_full(self):
        self.assertEqual(rs.gate_value(), "entropy on 2.5 off 1.5 ema 0.5 dwell 4 warm 8")

    def test_options_override_defaults_and_none_keeps_them(self):
        self.assertEqual(rs.gate_value("entropy", on=3.0, off=None, warm=0),
                         "entropy on 3.0 off 1.5 ema 0.5 dwell 4 warm 0")

    def test_writer_refusals(self):
        for kw in ({"on": 1.0}, {"ema": 0.0}, {"ema": 1.5}, {"dwell": -1}, {"warm": -2}, {"bogus": 1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                rs.gate_value("entropy", **kw)
        with self.assertRaises(ValueError):
            rs.gate_value("margin")

    def test_reader_round_trip_of_the_writer(self):
        v = rs.gate_value("entropy", on=2.0, off=0.75, ema=0.2, dwell=6, warm=3)
        g = rs.parse_gate_value(v)
        self.assertEqual(g, {"on": 2.0, "off": 0.75, "ema": 0.2, "dwell": 6, "warm": 3})

    def test_reader_defaults_when_only_the_signal(self):
        self.assertEqual(rs.parse_gate_value("entropy"), dict(rs.GATE_DEFAULTS))

    def test_reader_refusals(self):
        bad = ["margin", "", "entropy on", "entropy on 2.5 on 3", "entropy foo 1", "entropy on abc", "entropy on nan",
               "entropy on inf", "entropy on 1_0", "entropy ema 0", "entropy ema 1.5", "entropy dwell -1", "entropy dwell 2.0",
               "entropy warm -3", "entropy on 1.0", "entropy on 2.0 off 2.0"]
        for v in bad:
            with self.assertRaises(ValueError, msg=v):
                rs.parse_gate_value(v)

    def test_reader_refuses_a_missing_or_bad_gate_in_a_spec(self):
        base = "\n".join(["host_layer 0", "donor_layer 0", "pick router", "weight 0.1", "donor_pack /p", "fwd_W a",
                          "fwd_in_mean b", "fwd_out_mean c", "bwd_W d", "bwd_in_mean e", "bwd_out_mean f"]) + "\n"
        rs.parse_spec_v3(base + "gate entropy on 2.5 off 1.5\n")          # ok
        with self.assertRaises(ValueError):
            rs.parse_spec_v3(base + "gate entropy on 1.0\n")              # off not below on, given as one value
        with self.assertRaises(ValueError):
            rs.parse_spec_v3(base + "gate margin on 2\n")


class TestGateSpecs(unittest.TestCase):
    def test_ungated_pool_spec_is_identical_to_no_gate_argument(self):
        # defaults identical to the ungated path: no gate argument (or None) writes the same text, and no row carries a gate key
        plain = rs.pool_spec_v3("donor pool test")
        self.assertEqual(plain, rs.pool_spec_v3("donor pool test", gate=None))
        self.assertFalse(any(x.startswith("gate ") for x in content_lines(plain)))   # (a key line; the header names the gate/ directory)
        for r in rs.parse_spec_v3(plain):
            self.assertNotIn("gate", r)

    def test_gated_pool_spec_puts_the_gate_in_every_row(self):
        text = rs.pool_spec_v3("gated", gate=rs.gate_value("entropy", on=2.2))
        rows = rs.parse_spec_v3(text)
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertEqual(r["gate"], "entropy on 2.2 off 1.5 ema 0.5 dwell 4 warm 8")
            self.assertEqual(rs.parse_gate_value(r["gate"])["on"], 2.2)

    def test_gated_text_differs_from_ungated_only_by_the_gate_lines(self):
        plain = content_lines(rs.pool_spec_v3("t"))
        gated = content_lines(rs.pool_spec_v3("t", gate=rs.gate_value()))
        self.assertEqual([x for x in gated if not x.startswith("gate ")], plain)
        self.assertEqual(sum(1 for x in gated if x.startswith("gate ")), 5)

    def test_gated_round_trip(self):
        rows = rs.parse_spec_v3(rs.pool_spec_v3("t", gate=rs.gate_value("entropy", ema=0.3)))
        self.assertEqual(rs.parse_spec_v3(rs.dump_rows_v3(rows)), rows)

    def test_the_v2_texts_have_no_gate(self):
        for text in (V2_ROUTER, V2_FIXED):
            self.assertFalse(any(x.startswith("gate ") for x in content_lines(text)))
            self.assertNotIn("gate", rs.parse_spec_v3(text)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
