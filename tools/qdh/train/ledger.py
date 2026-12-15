"""The trainer's ledger: one JSON line per record (append only, fsynced).  Record kinds:
  run       the start of a session (run dir, settings, mode: gate or fake)
  baseline  host alone on a set (TRAIN, a VALIDATION block, TEST): one line per repeat, with every question's outcome
  trial     one trial on TRAIN: params (physical and unit), spec path, per-question outcome and answers, reward,
            baseline reward on the same questions, verdict (kept | removed:below_baseline | void:... | invalid:...)
  gen       one generation closed: the kept trials, the parents the mean is built from, the pair diagnostics
  check     a candidate re-evaluated on a FRESH validation block against the incumbent (host alone or the elite)
  test      the final TEST run (host alone and the elite); never read by the optimiser
A torn last line (a kill during a write) is skipped with a count, never fatal.
"""
import json
import os
import time


class Ledger:
    def __init__(self, path):
        self.path = path
        self.skipped = 0

    def append(self, rec):
        rec = dict(rec)
        rec.setdefault("ts", time.strftime("%F %T"))
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def read(self):
        self.skipped = 0
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    self.skipped += 1
        return out
