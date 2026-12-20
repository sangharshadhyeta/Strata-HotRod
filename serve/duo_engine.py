"""One strata-duo process (--both) that owns two engines: the Qwen host and the donor (serve/server.py).

The process prints its lines tagged `qwen: <line>` or `ds4: <line>`, and its front end prints `duo: hand-over A -> B`
when it switches the card.  Commands go out tagged the same way (`qwen GEN ...`, `ds4 GEN ...`).  Each DuoLane is a
StrataEngine (the request code is the same) whose pipes are this process's tagged lines.  The donor pins on the Monitor
are driven from the hand-over and the donor's own lines (donor_mark in serve/server.py).
"""
from __future__ import annotations

import queue
import subprocess
import threading
import time

from serve.server import ENGINE_READY_S, ENGINE_SILENCE_S, EngineDied, StrataEngine
from serve.winjob import contain

HOST, DONOR = "qwen", "ds4"


class DuoLane(StrataEngine):
    """One engine of the duo: StrataEngine's request code over the duo process's tagged lines."""

    def __init__(self, duo: "DuoEngine", tag: str):
        StrataEngine.__init__(self, duo.spawn[0], duo.spawn[1], lazy=True)     # sets the request state, starts nothing
        self.duo, self.tag = duo, tag
        self.lines: queue.Queue = queue.Queue()
        self.ended = True

    @property
    def silence_s(self):
        return self.duo.silence_s

    def alive(self) -> bool:
        return self.duo.alive() and not self.ended

    def _write_line(self, text: str):
        self.duo.write(self.tag, text)

    def death_note(self) -> str:
        return self.duo.death_note()

    def exit_code(self):
        return self.duo.exit_code()


class DuoEngine:
    """The duo process as one object for Service: requests go to the lane named by lane_of(model), through one FIFO."""

    def __init__(self, exe: str, args: list[str], donor_model: str | None = None, on_donor=None, log: str | None = None,
                 env: dict | None = None, cwd: str | None = None, lazy: bool = False):
        self.spawn = (exe, list(args), cwd, log, env, False, None)
        self.donor_model = donor_model
        self.on_donor = on_donor               # req dict -> None: the donor_mark call (the Monitor's donor pins)
        self.silence_s = ENGINE_SILENCE_S
        self.gpu_busy = None
        self.wlock = threading.Lock()
        self.proc = None
        self.log_file = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        self.lanes = {HOST: DuoLane(self, HOST), DONOR: DuoLane(self, DONOR)}
        self.cur = self.lanes[HOST]            # the lane of the request being generated (the FIFO runs one at a time)
        self.unloaded = lazy
        if lazy:                               # --lazy: the first request starts it (Service calls restart)
            return
        self.pin = None                        # the donor pin's state: None, or the phase the open pin is in
        self.read_rate = 0.0
        self.start()

    # ---- routing
    def lane_of(self, req) -> str:
        """The lane tag for a request: the donor when the request names donor_model, else the host."""
        model = req.get("model") if isinstance(req, dict) else None
        return DONOR if self.donor_model and model == self.donor_model else HOST

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        tag = sampling.get("_strata_lane", HOST) if isinstance(sampling, dict) else HOST
        lane = self.cur = self.lanes.get(tag, self.lanes[HOST])
        if embeddings is not None:
            yield from lane.generate(ids, max_new, sampling, cancel, embeddings=embeddings)
        else:
            yield from lane.generate(ids, max_new, sampling, cancel)

    @property
    def last(self):
        return self.cur.last

    @last.setter
    def last(self, value):
        self.cur.last = value

    def __getattr__(self, name):
        # everything else (info, max_context, known_ctx, batch, ...) is the host's, as Service reads it
        lanes = self.__dict__.get("lanes")
        if lanes is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(lanes[HOST], name)

    # ---- process
    def start(self) -> None:
        exe, args, cwd, _log, env, _, _ = self.spawn
        queues = {tag: queue.Queue() for tag in self.lanes}
        for tag, lane in self.lanes.items():
            lane.lines, lane.ended = queues[tag], False
        proc = subprocess.Popen([exe, *args], cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=self.log_file, text=True, encoding="utf-8", errors="replace", bufsize=1)
        contain(proc)
        self.proc, self.unloaded = proc, False
        threading.Thread(target=self._pump, args=(proc, queues), daemon=True).start()
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = None if ENGINE_READY_S is None else time.monotonic() + ENGINE_READY_S
        for lane in self.lanes.values():
            while True:
                left = None if deadline is None else max(0.1, deadline - time.monotonic())
                try:
                    line = lane.lines.get(timeout=left)
                except queue.Empty:
                    self.close()
                    raise EngineDied(f"the duo engine's {lane.tag} did not report READY within {ENGINE_READY_S:.0f} s")
                if line is None:
                    raise EngineDied(f"the duo engine exited before its {lane.tag} was ready")
                if line.startswith("INFO "):
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        lane.info[k] = int(v) if v.lstrip("-").isdigit() else v
                if line.startswith("READY"):
                    f = line.split()
                    lane.max_context = lane.known_ctx = int(f[1])
                    lane.can_stop = "stop" in f[2:]
                    break
        for lane in self.lanes.values():
            lane.ended = False

    def _pump(self, proc, queues: dict) -> None:
        """The duo's stdout: each tagged line to its lane's queue, and the hand-over and donor lines to the donor pins.
        The queues are this process's own: a restart makes new ones, and this pump's end never reaches them."""
        for line in proc.stdout:
            line = line.rstrip("\n")
            tag, _, rest = line.partition(": ")
            if tag == "duo":
                self._hand_over(rest)
                continue
            if tag not in queues:
                continue
            if tag == DONOR:
                self._donor_line(rest)
            queues[tag].put(rest)
        if self.proc is proc:                  # a killed process's pump must not mark its successor's lanes
            for lane in self.lanes.values():
                lane.ended = True
        for q in queues.values():
            q.put(None)

    def _hand_over(self, rest: str) -> None:
        f = rest.split()
        if len(f) != 4 or f[0] != "hand-over" or f[2] != "->":
            return
        if f[3] == DONOR:
            self.pin_open("read")
        elif f[1] == DONOR:
            self.pin_close()

    def _donor_line(self, rest: str) -> None:
        if rest.startswith("T "):
            if self.pin != "write":
                self.pin_open("write")
        elif rest.startswith("PP "):
            f = rest.split()
            if len(f) >= 4 and f[1].isdigit() and f[2].isdigit() and float(f[3]) > 0:
                self.read_rate = 1000.0 * int(f[1]) / float(f[3])
                self.post({"ctx": {"tokens": int(f[1]), "max": self.lanes[DONOR].max_context},
                           "rates": {"read": round(self.read_rate, 1), "decode": 0.0}})
        elif rest.startswith("DONE"):
            self.pin_close()

    # ---- donor pins
    def pin_open(self, phase: str) -> None:
        if self.pin == phase:
            return
        self.pin = phase
        self.post({"active": True, "phase": phase})

    def pin_close(self) -> None:
        if self.pin is None:
            return
        self.pin = None
        self.post({"active": False})

    def post(self, req: dict) -> None:
        if self.on_donor is None:
            return
        try:
            self.on_donor(req)
        except Exception as e:                   # noqa: BLE001 - a bad pin must not stop the duo's lines
            print(f"[strata] duo donor pin: {e}", flush=True)

    # ---- lifecycle
    def write(self, tag: str, text: str) -> None:
        with self.wlock:
            self.proc.stdin.write(f"{tag} {text}\n")
            self.proc.stdin.flush()

    def alive(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None and not any(l.ended for l in self.lanes.values())

    def exit_code(self):
        return self.proc.poll() if self.proc is not None else None

    def death_note(self) -> str:
        return f"The duo engine stopped (exit code {self.exit_code()}); the next request starts it again."

    def restart(self, tries: int = 3) -> None:
        err = None
        for _ in range(tries):
            try:
                self.start()
                return
            except EngineDied as e:
                err = e
                time.sleep(2.0)
        raise err

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        for tag in self.lanes:
            try:
                self.write(tag, "QUIT")
            except (OSError, ValueError):
                break
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        self.proc = None

    def unload(self) -> None:
        self.close()
        self.unloaded = True
