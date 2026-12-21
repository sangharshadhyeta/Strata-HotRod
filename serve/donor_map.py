"""serve/donor_map.py - the donor's expert map and memory for the Monitor (config "sequential": the donor is another server).

A small background probe fetches the donor's GET /metrics every SAMPLE_S seconds (the same cadence as the sampler, with the
same timeout) and keeps the last good answer.  view() shapes it as engine.donor.residency (the host's residency shape:
layers, experts, rows, resident) plus the donor's expert VRAM and RAM store.  Nothing here reads the donor's files.

Donor /metrics fields used (the donor's serve/server.py, read only):
  residency          metrics() -> residency_view(): the engine's map file (v 1: layers, experts, rows, resident, swaps, round)
  engine.expert_cache_mib, engine.ram_experts   the INFO line the engine prints at start (src/dsv41/ds4_model.cu INFO context=...)
  engine.ram_store_gb                           not printed by the donor today: read when a donor adds it, else None
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from serve.telemetry import SAMPLE_S


def _rows_ok(r) -> bool:
    return isinstance(r, dict) and isinstance(r.get("rows"), list) and bool(r["rows"]) and all(isinstance(x, str) for x in r["rows"])


def shape(metrics: dict) -> dict:
    """The donor's /metrics dict as the host shows it: {"residency": {...} or None, "vram_mib", "ram_experts", "ram_store_gb"}.
    A residency without drawable rows is kept as None (the page then says so); the counts stay."""
    res = metrics.get("residency") if isinstance(metrics, dict) else None
    eng = metrics.get("engine") if isinstance(metrics, dict) else None
    eng = eng if isinstance(eng, dict) else {}
    drawable = _rows_ok(res)
    residency = None
    if drawable:
        residency = {k: res.get(k) for k in ("layers", "experts", "rows", "resident", "swaps", "round", "quality_swaps")}
    rs = eng.get("ram_store_gb")
    return {"residency": residency, "vram_mib": eng.get("expert_cache_mib"), "ram_experts": eng.get("ram_experts"),
            "ram_store_gb": rs if isinstance(rs, (int, float)) and not isinstance(rs, bool) else None,
            "map_note": None if drawable else ("the donor answers no expert map" if not res else "the donor's map has no rows")}


class DonorMap:
    """The probe.  fetch(url, key, timeout) is injectable for tests; the default reads the donor's GET /metrics."""

    def __init__(self, donor_url: str, donor_key=None, interval_s: float = SAMPLE_S, timeout_s: float = SAMPLE_S, fetch=None,
                 start: bool = True):
        self.url = donor_url.rstrip("/") + "/metrics"
        self.key = donor_key
        self.interval_s, self.timeout_s = interval_s, timeout_s
        self.fetch = fetch or self._http_fetch
        self.last = None            # the shaped view of the last good answer
        self.error = None           # why the last poll failed (None when it answered)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if start:
            self._thread = threading.Thread(target=self._run, name="donor-map", daemon=True)
            self._thread.start()

    def _http_fetch(self, url: str, key, timeout: float) -> dict:
        headers = {"Authorization": "Bearer " + str(key)} if key else {}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
            return json.load(resp)

    def poll(self) -> None:
        try:
            out = shape(self.fetch(self.url, self.key, self.timeout_s))
            err = None
        except (OSError, ValueError, urllib.error.URLError) as e:
            out, err = None, f"{type(e).__name__}: {e}"
        with self._lock:
            self.error = err
            if out is not None:
                self.last = out

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()

    def view(self) -> dict:
        """engine.donor fields: the last shaped answer, or residency None while the donor does not answer."""
        with self._lock:
            base = dict(self.last) if self.last else {"residency": None, "vram_mib": None, "ram_experts": None, "ram_store_gb": None,
                                                       "map_note": None}
            base["error"] = self.error
        return base
