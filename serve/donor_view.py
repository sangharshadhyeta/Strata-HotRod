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
        return fetch_metrics(self.url, self.key, self.interval_s)

    def poll(self, m: dict) -> None:
        phase, decode, read, held, window = donor_reading(m)
        if phase is None:                         # idle or unloaded: the last speeds and context stay on the Monitor
            return
        if phase != self.phase:
            self.monitor({"active": True, "phase": phase})
            self.phase = phase
        self.monitor({"rates": {"decode": float(decode), "read": float(read)}, "ctx": {"tokens": int(held), "max": int(window)},
                      "prompt": donor_prompt(m), "gen": donor_gen(m)})


def fetch_metrics(url: str, key, timeout: float) -> dict:
    """GET <url>/metrics of the donor server (the bearer key when it has one); raises OSError or ValueError."""
    headers = {"Authorization": "Bearer " + str(key)} if key else {}
    req = urllib.request.Request(url.rstrip("/") + "/metrics", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def donor_prompt(m: dict) -> dict:
    """The donor's prompt progress from its /metrics live: {"read": tokens read so far, "total": the prompt's tokens} while it reads, else zeros."""
    live = m.get("live") or {}
    if live.get("state") != "reading":
        return {"read": 0, "total": 0}
    return {"read": int(live.get("prompt_read") or 0), "total": int(live.get("prompt_total") or 0)}


def donor_gen(m: dict) -> dict:
    """The donor's decode progress from its /metrics live while it generates: tokens written, the request's token limit, tokens per second."""
    live = m.get("live") or {}
    if live.get("state") != "generating":
        return {"generated": 0, "max_tokens": 0, "tok_s": 0.0}
    return {"generated": int(live.get("generated") or 0), "max_tokens": int(live.get("max_tokens") or 0), "tok_s": float(live.get("tok_s") or 0.0)}


def donor_reading(m: dict):
    """The donor's reading from its /metrics: (phase, decode, read, held, window) with phase "read" (reading), "write"
    (generating), or None (idle or unloaded).  The one place the donor's fields are read: DonorView and DonorWatch share it."""
    live = m.get("live") or {}
    hw = m.get("hardware") or {}
    phase = {"reading": "read", "generating": "write"}.get(live.get("state"))
    if phase is None:
        return None, 0.0, 0.0, 0, 0
    if phase == "read":
        decode, read = 0.0, hw.get("prefill_tok_s_now") or live.get("prefill_tok_s_mean") or 0.0
        held = live.get("prompt_read") or 0
    else:
        decode, read = live.get("tok_s") or 0.0, 0.0
        held = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0)
    window = (m.get("engine") or {}).get("max_context") or 0
    return phase, float(decode), float(read), int(held), int(window)


# the donor engine's own About facts (its /metrics "engine"): the DeepSeek section's Model and engine rows
DONOR_INFO_KEYS = ("model", "version", "max_context", "kv", "kv_resident", "expert_slots", "expert_cache_mib", "spec", "mtp_max",
                   "lookup", "images", "cvec")


class DonorWatch:
    """The donor's pins and speeds on the Monitor at all times, not only during a step (serve/step_mode.py, serve/sequential.py):
    a thread polls the donor's /metrics once per sample period (serve/telemetry.py SAMPLE_S), the same cadence and timeout as
    DonorProbe, and posts through the host's monitor function (serve/server.py donor_mark).  A donor reading posts
    {"active": true, "phase": "read"} with its read speed and context; a donor generating posts phase "write" with its decode
    speed and context; a change to idle posts {"active": false} (closing the span).  Idle with nothing changed posts nothing.

    No double posting with a step's DonorView: while busy() is true (the step's view is running and posts its own readings)
    the watch posts nothing and forgets its phase.  A poll that fails, or any other error, is skipped: it never raises."""

    def __init__(self, donor_url: str, donor_key, monitor, busy=lambda: False, interval_s: float = SAMPLE_S):
        self.url = donor_url.rstrip("/")
        self.key = donor_key
        self.monitor = monitor
        self.busy = busy
        self.interval_s = interval_s
        self.phase = None
        self.stopping = threading.Event()
        self.thread = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="donor-watch", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()

    def _run(self) -> None:
        while not self.stopping.is_set():
            self.check()
            self.stopping.wait(self.interval_s)

    def check(self) -> None:
        try:
            m = fetch_metrics(self.url, self.key, self.interval_s)
        except Exception:  # noqa: BLE001 - a donor that does not answer, or answers oddly, is skipped this period
            return
        try:
            self.post_info(m)
            self.poll(m)
        except Exception:  # noqa: BLE001 - the pins are best effort: a bad payload never stops the watch
            pass

    def post_info(self, m: dict) -> None:
        """The donor's own engine facts (its About items: version, K/V, experts in VRAM, drafting), posted when they change."""
        e = m.get("engine") if isinstance(m, dict) else None
        if not isinstance(e, dict):
            return
        info = {k: e[k] for k in DONOR_INFO_KEYS if e.get(k) is not None}
        if info and info != getattr(self, "_info", None):
            self._info = info
            self.monitor({"info": info})

    def poll(self, m: dict) -> None:
        if self.busy():                           # a step's DonorView is posting: it owns the pins now
            self.phase = None
            return
        phase, decode, read, held, window = donor_reading(m)
        if phase is None:
            if self.phase is not None:            # the donor went idle: close the span this watch opened
                self.monitor({"active": False})
                self.phase = None
            return
        if phase != self.phase:
            self.monitor({"active": True, "phase": phase})
            self.phase = phase
        self.monitor({"rates": {"decode": decode, "read": read}, "ctx": {"tokens": held, "max": window}, "prompt": donor_prompt(m), "gen": donor_gen(m)})


class DonorProbe:
    """Whether the donor answers at all (sequential mode, config "sequential".donor_url): GET <donor_url>/health once per
    sample period (serve/telemetry.py SAMPLE_S), with a timeout of the same period; the result is cached for the Monitor's
    header pill (engine.donor.up, engine.donor.reported_model).  It never blocks a request and never raises: an answer that
    fails in any way is "down"."""

    def __init__(self, donor_url: str, interval_s: float = SAMPLE_S):
        self.url = donor_url.rstrip("/")
        self.interval_s = interval_s
        self.up = False
        self.reported_model = None      # the model name the donor's last /health answer carried (kept while it is down)
        self.stopping = threading.Event()
        self.thread = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="donor-probe", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()

    def _run(self) -> None:
        while not self.stopping.is_set():
            self.check()
            self.stopping.wait(self.interval_s)

    def check(self) -> None:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=self.interval_s) as resp:
                body = json.load(resp)
            model = body.get("model") if isinstance(body, dict) else None
            self.up = True
            if isinstance(model, str) and model:
                self.reported_model = model[:80]
        except Exception:  # noqa: BLE001 - a donor that does not answer is simply down
            self.up = False

    def view(self) -> dict:
        return {"up": bool(self.up), "reported_model": self.reported_model}
