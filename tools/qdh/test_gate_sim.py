#!/usr/bin/env python3
"""Tests for the demand gate's pure-Python reference (tools/qdh/gate/gate_sim.py): the state machine (warm-up, hysteresis, dwell, ema,
NaN handling, counters, no look-ahead), the entropy signal and the accepted-row rule.  Pure Python: no numpy, no GPU, no file.
Run:  CUDA_VISIBLE_DEVICES="" /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/test_gate_sim.py
"""
import importlib.util
import math
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("gate_sim", os.path.join(HERE, "gate", "gate_sim.py"))
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

NAN = float("nan")


def run(gate, sigs, rows=1):
    """Feeds the signals in order; returns the state AFTER each observe (the state of the next window)."""
    out = []
    for s in sigs:
        gate.observe(s, rows)
        out.append(gate.on())
    return out


class TestDefaults(unittest.TestCase):
    def test_defaults_are_the_engine_defaults(self):
        g = gs.DemandGate()
        self.assertEqual((g.t_on, g.t_off, g.a, g.dwell, g.warm), (2.5, 1.5, 0.5, 4, 8))
        self.assertFalse(g.on())

    def test_starts_off_and_holds_off_through_warm_up(self):
        # warm N: windows 1..N run OFF whatever the signal; the decision after window N (the state of window N + 1) may be on
        g = gs.DemandGate(warm=5, dwell=0)
        states = run(g, [9.0] * 5)
        self.assertEqual(states, [False, False, False, False, True])
        self.assertEqual(g.win_off, 5)
        self.assertEqual(g.win_on, 0)


class TestSwitching(unittest.TestCase):
    def test_enters_on_above_t_on(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        self.assertEqual(run(g, [1.0, 2.6]), [False, True])

    def test_exactly_t_on_does_not_enter(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        self.assertEqual(run(g, [2.5]), [False])

    def test_hysteresis_between_the_thresholds_keeps_the_state(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        self.assertEqual(run(g, [3.0, 2.0, 1.6]), [True, True, True])   # between off and on: stays on
        self.assertEqual(run(g, [1.4]), [False])                        # below off: leaves
        self.assertEqual(run(g, [2.0]), [False])                        # between again: stays off

    def test_leaves_on_below_t_off(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        self.assertEqual(run(g, [3.0, 1.0]), [True, False])

    def test_dwell_holds_a_state(self):
        g = gs.DemandGate(warm=0, dwell=3, ema=1.0, on=2.5, off=1.5)
        # the first switch is not held (since starts at W); after it, the state holds for W windows
        states = run(g, [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(states, [True, True, True, False, False, False, False])   # on for windows 2..4 (W = 3)
        self.assertEqual(g.switches, 2)

    def test_dwell_zero_switches_every_window(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        self.assertEqual(run(g, [3.0, 0.0, 3.0, 0.0]), [True, False, True, False])

    def test_off_then_on_needs_the_dwell_too(self):
        g = gs.DemandGate(warm=0, dwell=2, ema=1.0, on=2.5, off=1.5)
        states = run(g, [3.0, 3.0, 0.0, 0.0, 0.0, 3.0, 3.0])
        self.assertEqual(states, [True, True, False, False, False, True, True])


class TestEma(unittest.TestCase):
    def test_first_sample_initialises_the_ema(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=0.25)
        g.observe(4.0, 1)
        self.assertEqual(g.ema(), 4.0)

    def test_ema_update_formula(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=0.25)
        g.observe(4.0, 1)
        g.observe(0.0, 1)
        self.assertAlmostEqual(g.ema(), 0.25 * 0.0 + 0.75 * 4.0)
        g.observe(8.0, 1)
        self.assertAlmostEqual(g.ema(), 0.25 * 8.0 + 0.75 * 3.0)

    def test_ema_one_is_the_last_sample(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0)
        for s in (1.0, 5.0, 2.0):
            g.observe(s, 1)
        self.assertEqual(g.ema(), 2.0)

    def test_a_single_spike_does_not_switch_with_a_slow_ema(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=0.1, on=2.5, off=1.5)
        self.assertEqual(run(g, [0.5] * 5 + [6.0]), [False] * 6)   # 0.1 * 6 + 0.9 * 0.5 = 1.05, below on


class TestNan(unittest.TestCase):
    def test_nan_is_not_observed_but_counts_as_a_window(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0)
        g.observe(1.0, 1)
        before = g.ema()
        g.observe(NAN, 3)
        self.assertEqual(g.ema(), before)
        self.assertEqual(g.win_off, 2)
        self.assertEqual(g.tok_off, 4)
        self.assertEqual(g.n_off, 1)

    def test_nan_does_not_count_toward_the_first_sample(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=0.5)
        g.observe(NAN, 1)
        g.observe(3.0, 1)
        self.assertEqual(g.ema(), 3.0)   # the first FINITE sample initialises

    def test_nan_only_never_switches(self):
        g = gs.DemandGate(warm=0, dwell=0)
        self.assertEqual(run(g, [NAN] * 10), [False] * 10)


class TestCounters(unittest.TestCase):
    def test_counts_windows_rows_switches_and_means(self):
        g = gs.DemandGate(warm=0, dwell=0, ema=1.0, on=2.5, off=1.5)
        g.observe(1.0, 2)    # run off, sig 1.0
        g.observe(3.0, 4)    # run off, sig 3.0, switches on for the next
        g.observe(2.0, 5)    # run on, sig 2.0 (between: stays on)
        g.observe(0.0, 1)    # run on, sig 0.0, switches off for the next
        self.assertEqual((g.win_off, g.win_on), (2, 2))
        self.assertEqual((g.tok_off, g.tok_on), (6, 6))
        self.assertEqual(g.switches, 2)
        self.assertAlmostEqual(g.sum_off / g.n_off, 2.0)
        self.assertAlmostEqual(g.sum_on / g.n_on, 1.0)
        self.assertEqual(g.n_on + g.n_off, 4)


class TestNoLookAhead(unittest.TestCase):
    def test_the_state_after_n_windows_depends_only_on_the_first_n(self):
        seq = [0.3, 2.9, 2.8, 0.1, 3.5, 3.4, 1.2, 0.2, 2.7, 2.6, 2.5, 0.0]
        full = run(gs.DemandGate(warm=2, dwell=2, ema=0.5, on=2.5, off=1.5), seq)
        for n in range(1, len(seq) + 1):
            prefix = run(gs.DemandGate(warm=2, dwell=2, ema=0.5, on=2.5, off=1.5), seq[:n])
            self.assertEqual(prefix[-1], full[n - 1], "state after %d windows" % n)

    def test_changing_a_later_sample_does_not_change_an_earlier_state(self):
        a = run(gs.DemandGate(warm=0, dwell=0, ema=1.0), [3.0, 0.0, 3.0, 0.0])
        b = run(gs.DemandGate(warm=0, dwell=0, ema=1.0), [3.0, 0.0, 0.0, 9.0])
        self.assertEqual(a[:2], b[:2])


class TestEntropy(unittest.TestCase):
    def test_uniform_is_log_n(self):
        self.assertAlmostEqual(gs.entropy_nats([0.0] * 8), math.log(8))

    def test_one_hot_is_near_zero(self):
        self.assertLess(gs.entropy_nats([50.0, 0.0, 0.0]), 1e-12)

    def test_minus_inf_entries_contribute_nothing(self):
        ninf = float("-inf")
        self.assertAlmostEqual(gs.entropy_nats([1.0, ninf, 1.0]), math.log(2))

    def test_shift_invariant(self):
        a = gs.entropy_nats([0.1, 2.0, -1.0])
        b = gs.entropy_nats([100.1, 102.0, 99.0])
        self.assertAlmostEqual(a, b, places=9)

    def test_nan_row_is_nan(self):
        self.assertTrue(math.isnan(gs.entropy_nats([0.0, NAN])))

    def test_all_minus_inf_is_nan(self):
        self.assertTrue(math.isnan(gs.entropy_nats([float("-inf")] * 3)))

    def test_matches_the_direct_formula(self):
        logits = [0.5, -0.2, 1.7, 0.0]
        z = sum(math.exp(x) for x in logits)
        p = [math.exp(x) / z for x in logits]
        self.assertAlmostEqual(gs.entropy_nats(logits), -sum(q * math.log(q) for q in p), places=12)


class TestAcceptedRow(unittest.TestCase):
    def test_all_drafts_confirmed_gives_the_last_row(self):
        tokens = [5, 6, 7, 8]      # fed-back 5, drafts 6, 7, 8
        out = [6, 7, 8, 9]         # the model picks 6 after 5, 7 after 6, 8 after 7, 9 after 8
        self.assertEqual(gs.accepted_row(tokens, out), 3)

    def test_first_unconfirmed_draft_ends_the_window(self):
        tokens = [5, 6, 7, 8]
        out = [6, 4, 8, 9]         # row 1 picks 4, so draft 7 (tokens[2]) is not confirmed: row 1 is the last emitted
        self.assertEqual(gs.accepted_row(tokens, out), 1)

    def test_a_single_row_window(self):
        self.assertEqual(gs.accepted_row([5], [9]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
