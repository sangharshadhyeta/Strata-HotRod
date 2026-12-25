"""state_gate.py - the give-up state rule of docs/LOOP-SIGNAL-2.md (living-model), read live from the capture ring.

Off unless STRATA_STATE_GATE="<level>:<window>:<capture dir>" is set.  The engine appends its router samples (kind D: the top
router ids per layer, every few decode tokens) to the ring's open .part file while it writes a reply.  This reads the new bytes,
takes each layer's top-1 expert, and measures the share of layers whose top-1 changed since the previous sample.  The rule fires
when the mean of the last <window> shares is above <level>.  Level and window are chosen from a measurement on recorded replies
(0.966 over 16 samples fired on 10% of unflagged replies there); they are not derived by the engine.
One request at a time: with two host replies writing at once their samples are told apart by request id, the first seen wins.
"""
import io
import os
import time
from collections import deque

from serve import capture_format as CF


class StateGate:
    def __init__(self, level: float, window: int, directory: str):
        self.level, self.window, self.dir = level, window, directory
        self.path, self.off = self._newest(), 0
        if self.path:
            self.off = os.path.getsize(self.path)             # only what is written from here on
        self.since = time.time() - 0.3
        self.req = None
        self.ord, self.cur, self.prev = None, {}, None
        self.shares = deque(maxlen=window)
        self.samples, self.peak, self.fired = 0, 0.0, None

    @classmethod
    def from_env(cls):
        spec = os.environ.get("STRATA_STATE_GATE")
        if not spec:
            return None
        level, window, directory = spec.split(":", 2)
        return cls(float(level), int(window), directory)

    def _newest(self):
        best = None
        for name in os.listdir(self.dir):
            if name.startswith("eng-") and name.endswith((".part", ".cap")):
                p = os.path.join(self.dir, name)
                try:
                    m = os.stat(p).st_mtime
                except OSError:
                    continue
                if best is None or m > best[0]:
                    best = (m, p)
        return best and best[1]

    def poll(self) -> bool:
        """Reads what was appended since the last call; True once the rule has fired."""
        if self.fired is not None:
            return True
        self._read()
        newest = self._newest()
        if newest and newest != self.path:                    # a new segment (the old one is closed, maybe renamed)
            old = self.path
            if old and old.endswith(".part") and newest == old[:-5] + ".cap":
                self.path = newest
            else:
                self.path, self.off = newest, 0
            self._read()
        return self.fired is not None

    def _read(self):
        if not self.path:
            return
        try:
            with open(self.path, "rb") as f:
                if self.off == 0:
                    CF.read_header(f)
                    self.off = f.tell()
                f.seek(self.off)
                data = f.read()
        except (OSError, ValueError):
            return
        pos = 0
        while pos + CF._REC.size <= len(data):
            n = CF._REC.unpack_from(data, pos)[0]
            end = pos + CF._REC.size + n
            if end > len(data):
                break                                         # a record still being written
            for kind, meta, arrays in CF.read_records(io.BytesIO(data[pos:end])):
                if kind == "D" and meta.get("t", 0) >= self.since:
                    self._row(meta, arrays)
            pos = end
        self.off += pos

    def _row(self, meta, arrays):
        if self.req is None:
            self.req = meta["req"]
        if meta["req"] != self.req:
            return
        if meta["ord"] != self.ord:
            self._close()
            self.ord, self.cur = meta["ord"], {}
        self.cur[meta["layer"]] = arrays["ids"][0]

    def _close(self):
        """A sample is complete when the next one starts."""
        if not self.cur:
            return
        if self.prev:
            common = [l for l in self.cur if l in self.prev]
            if common:
                self.shares.append(sum(self.cur[l] != self.prev[l] for l in common) / len(common))
                self.samples += 1
                if len(self.shares) == self.window:
                    mean = sum(self.shares) / self.window
                    self.peak = max(self.peak, mean)
                    if mean > self.level and self.fired is None:
                        self.fired = self.samples
        self.prev = self.cur

    def report(self) -> dict:
        return {"level": self.level, "window": self.window, "samples": self.samples, "peak": round(self.peak, 4),
                "fired_at_sample": self.fired}


def enabled() -> bool:
    return bool(os.environ.get("STRATA_STATE_GATE"))


class StateTrigger:
    """The state rule in step_trigger.Trigger's place: add()/final()/fired/rows.  It never reads the text."""
    by_state = True

    def __init__(self):
        self.gate, self.fired, self.rows, self._started = StateGate.from_env(), None, [], False

    def add(self, t: float, s: str) -> bool:
        if not self._started:                                 # samples from the reply's first text on, not the prompt's
            self.gate.since, self._started = time.time() - 0.3, True
        return self._check()

    def final(self) -> bool:
        return self._started and self._check()

    def _check(self) -> bool:
        if self.gate.poll():
            self.fired = 1
        return self.fired is not None

    def report(self) -> dict:
        return self.gate.report()


class Silent:
    """No rule at all: the donor's leg, which writes nothing into the capture ring."""
    by_state, fired, rows = True, None, []

    def add(self, t: float, s: str) -> bool:
        return False

    def final(self) -> bool:
        return False
