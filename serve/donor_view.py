"""serve/donor_view.py - the donor's live readings on this server's Monitor during a sequential hand-off (serve/sequential.py).

start() when the hand-off starts, stop() when the donor's answer ends or the hand-off fails.  While it runs, a thread reads the
donor server's own GET /metrics once per sample period (serve/telemetry.py SAMPLE_S) and posts to the host's monitor function
(serve/server.py donor_mark): the donor's speeds {"rates": {"decode", "read"}} while it generates or reads, its context fill
{"ctx": {"tokens", "max"}}, and {"active": true, "phase": "read" | "write"} when its phase changes.  A poll the donor does not
answer is skipped.  An idle donor posts nothing, so the Monitor keeps its last speeds and context.
"""
from __future__ import annotations

import json
import threading
import urllib.request

from serve.telemetry import SAMPLE_S


class DonorView:
    def __init__(self, donor_url: str, donor_key, monitor, interval_s: float = SAMPLE_S):
        self.url = donor_url.rstrip("/")
        self.key = donor_key
        self.monitor = monitor
        self.interval_s = interval_s
        self.phase = None
        self.stopping = threading.Event()
        self.thread = None

    def start(self) -> None:
        self.stop()
        self.phase = None
        self.stopping.clear()
        self.thread = threading.Thread(target=self._run, name="donor-view", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        t, self.thread = self.thread, None
        if t is not None:
            t.join()

    def _run(self) -> None:
        while not self.stopping.is_set():
            try:
                self.poll(self.fetch())
            except (OSError, ValueError):
                pass                              # the donor did not answer this poll
            self.stopping.wait(self.interval_s)

    def fetch(self) -> dict:
        headers = {"Authorization": "Bearer " + str(self.key)} if self.key else {}
        req = urllib.request.Request(self.url + "/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=self.interval_s) as resp:
            return json.load(resp)

    def poll(self, m: dict) -> None:
        live = m.get("live") or {}
        hw = m.get("hardware") or {}
        phase = {"reading": "read", "generating": "write"}.get(live.get("state"))
        if phase is None:                         # idle or unloaded: the last speeds and context stay on the Monitor
            return
        if phase != self.phase:
            self.monitor({"active": True, "phase": phase})
            self.phase = phase
        if phase == "read":
            decode, read = 0.0, hw.get("prefill_tok_s_now") or live.get("prefill_tok_s_mean") or 0.0
            held = live.get("prompt_read") or 0
        else:
            decode, read = live.get("tok_s") or 0.0, 0.0
            held = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0)
        window = (m.get("engine") or {}).get("max_context") or 0
        self.monitor({"rates": {"decode": float(decode), "read": float(read)}, "ctx": {"tokens": int(held), "max": int(window)}})
