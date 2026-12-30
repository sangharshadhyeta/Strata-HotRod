#!/usr/bin/env python3
"""Pure-Python reference of the QDH demand gate (include/strata/qdh/demand_gate.hpp, src/qdh/row_decode.cpp gate_window, and the
window-end hook qdh_gate_window in src/core/verify.cpp).  The C++ must agree with this line by line; the test is test_gate_sim.py.

Spec key:  gate entropy [on T] [off T] [ema A] [dwell W] [warm N]     (defaults: on 2.5, off 1.5, ema 0.5, dwell 4, warm 8)

State machine (DemandGate.observe), once per verify window, after the window has ended:
  windows += 1;  the window ran with the state BEFORE this call (accounting uses the old state).
  a finite signal sig: ema = sig for the first sample, else ema = A * sig + (1 - A) * ema;  obs += 1.   (NaN: not observed)
  since += 1  (windows since the last switch; starts at W, so the first switch is not held back by the dwell)
  if windows >= warm and since >= W and obs > 0:
      off -> on   when ema > on
      on  -> off  when ema < off
  a switch sets since = 0 and switches += 1.
  The return value is the state for the NEXT window: it uses only windows already run (no look-ahead).

Signal: entropy_nats(logits) = H of softmax(logits) over one row, in nats (float64, max-shifted; a -inf logit adds nothing).
Accepted row (the window's last emitted row): accepted_row(tokens, out) follows run()'s emitted(): the window ends at the first draft
tokens[t] that the row before it did not confirm (out[t - 1] != tokens[t]); row t - 1 produced the last emitted token.
"""
import math


class DemandGate:
    """Mirror of strata::qdh::DemandGate.  Defaults as demand_gate.hpp."""

    def __init__(self, on=2.5, off=1.5, ema=0.5, dwell=4, warm=8):
        self.t_on = float(on)
        self.t_off = float(off)
        self.a = float(ema)
        self.dwell = int(dwell)
        self.warm = int(warm)
        self._on = False
        self._windows = 0
        self._obs = 0
        self._since = self.dwell
        self._ema = 0.0
        self.win_on = self.win_off = 0
        self.tok_on = self.tok_off = 0
        self.switches = 0
        self.sum_on = self.sum_off = 0.0
        self.n_on = self.n_off = 0

    def on(self):
        return self._on

    def ema(self):
        return self._ema

    def observe(self, sig, rows):
        """One window has ended: its signal sig (NaN or inf: not observed) and its row count.  Returns True when the state changed."""
        rows = max(int(rows), 0)
        finite = math.isfinite(sig)
        if self._on:
            self.win_on += 1
            self.tok_on += rows
            if finite:
                self.sum_on += sig
                self.n_on += 1
        else:
            self.win_off += 1
            self.tok_off += rows
            if finite:
                self.sum_off += sig
                self.n_off += 1
        self._windows += 1
        if finite:
            self._ema = sig if self._obs == 0 else self.a * sig + (1.0 - self.a) * self._ema
            self._obs += 1
        self._since += 1
        was = self._on
        if self._windows >= self.warm and self._since >= self.dwell and self._obs > 0:
            if not self._on and self._ema > self.t_on:
                self._on = True
            elif self._on and self._ema < self.t_off:
                self._on = False
        changed = self._on != was
        if changed:
            self.switches += 1
            self._since = 0
        return changed


def entropy_nats(logits):
    """H = -sum p log p of softmax(logits), in nats.  NaN in the row gives NaN; -inf entries contribute nothing."""
    if any(x != x for x in logits):
        return float("nan")
    m = max(logits)
    if m == float("-inf"):
        return float("nan")
    s = 0.0
    w = 0.0
    for x in logits:
        d = x - m
        e = math.exp(d) if d != float("-inf") else 0.0
        if e > 0.0:
            s += e
            w += e * d
    h = math.log(s) - w / s
    return h if h >= 0.0 else 0.0


def accepted_row(tokens, out):
    """0-based index of the window's last emitted row (run()'s emitted(): the rows after the first unconfirmed draft are not emitted).
    tokens[0] is the fed-back token, tokens[1..] the drafts; out[t] the model's pick on row t."""
    T = len(tokens)
    last = T - 1
    for t in range(1, T):
        if tokens[t] != out[t - 1]:
            last = t - 1
            break
    return last
