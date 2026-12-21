"""The donor started on demand for one step (serve/step_mode.py): the launcher command of config "sequential".donor_launch, with the
computed RAM store and memory cap of the moment, waited for until it answers with the donor's model name, and stopped by exact PIDs.

Nothing here matches command lines by text: the donor's processes are found by their argv tokens (the same token list, compared
element by element) and by the parent links in /proc, and only those PIDs are signalled.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request

from serve.sequential import HandoffFailed

# The store and cap of a solo donor, computed from /proc/meminfo at the moment the host has been unloaded.
# headroom: the 8% of MemTotal the build guard (safe_build.sh) also keeps for the OS (the same share as duo/donor_launch.py).
# donor_fixed_mib / donor_other_mib: the donor's own memory outside its RAM store, measured on the evict-test kills
#   (shared 7.08 GB + other 3.6 GB, 10 Oct..21 Dec runs; evict_exp/log.txt 11:43-11:48): store = MemAvailable - headroom - fixed - other.
HEADROOM_FRAC = 0.08
DONOR_FIXED_MIB = 7300
DONOR_OTHER_MIB = 3700
MIN_STORE_GB = 2
KEEP_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "TMPDIR")   # the only variables the donor launcher inherits


def solo_store_cap(mem: dict) -> tuple[int, int]:
    """(DS4_STORE_GB, MEM_CAP_MIB) from a meminfo dict {MemTotal, MemAvailable} in MiB."""
    avail, total = int(mem["MemAvailable"]), int(mem["MemTotal"])
    head = int(HEADROOM_FRAC * total)
    cap = avail - head
    store = max(MIN_STORE_GB, int((cap - DONOR_FIXED_MIB - DONOR_OTHER_MIB) / 1024))
    return store, cap


def proc_table() -> dict:
    """{pid: (ppid, argv list)} of the processes that can be read (no shell is involved)."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            with open(f"/proc/{name}/cmdline", "rb") as f:
                argv = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
        except (OSError, ValueError, IndexError):
            continue
        table[int(name)] = (ppid, argv)
    return table


def descendants(pid: int, table: dict | None = None) -> list:
    table = proc_table() if table is None else table
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for c, (pp, _) in table.items():
            if pp == p and c not in out:
                out.append(c)
                todo.append(c)
    return out


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def server_pids(port: int) -> list:
    """The donor server processes on this port: argv has '--port' followed by the port, and an argv element that is the server file."""
    out = []
    for pid, (_, argv) in proc_table().items():
        if any(a.endswith("serve/server.py") for a in argv) and any(
                argv[i] == "--port" and argv[i + 1] == str(port) for i in range(len(argv) - 1)):
            out.append(pid)
    return out


class DonorLaunch:
    """The config's "donor_launch": {"command": [argv], "env": {...}, "info": abs path, "port": N, "health_url": url,
    "health_model": "the model name the health answer must carry", "ready_timeout_s": s, "stop_wait_s": s, "log": abs path}.
    The command starts the donor and writes its launcher pid into "info" (JSON {"pid": ...}) like duo/donor_launch.py does."""

    def __init__(self, cfg: dict):
        if not isinstance(cfg, dict):
            raise ValueError('"sequential".donor_launch must be an object')
        cmd = cfg.get("command")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise ValueError('"sequential".donor_launch.command must be a non-empty list of strings')
        for k in ("info", "health_url", "health_model", "log"):
            if not isinstance(cfg.get(k), str) or not cfg[k].strip():
                raise ValueError(f'"sequential".donor_launch.{k} must be a non-empty string')
        self.command = cmd
        self.env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        self.info, self.log = cfg["info"], cfg["log"]
        self.port = int(cfg.get("port", 8102))
        self.health_url, self.health_model = cfg["health_url"], cfg["health_model"]
        self.ready_timeout_s = float(cfg.get("ready_timeout_s", 900))
        self.stop_wait_s = float(cfg.get("stop_wait_s", 60))
        # the donor's hot list (optional, an absolute path in the pack beside its learned files): the engine's expert profile, read
        # hot-first at each start (preload_store) and saved at QUIT; the launcher keeps the start copy and merges the run at stop
        self.hotlist = cfg.get("hotlist")
        if self.hotlist is not None and (not isinstance(self.hotlist, str) or not self.hotlist.strip()):
            raise ValueError('"sequential".donor_launch.hotlist must be a non-empty string when given')
        self._hot_start: bytes | None = None   # the list as the engine was started with it (None: no start with a list)
        self.launcher_pid = None
        self.server_pid = None
        self.engine_pids: list = []

    def health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=3) as r:
                return self.health_model in r.read().decode("utf-8", "replace")
        except OSError:
            return False

    def _log(self, msg: str) -> None:
        print(f"[strata] donor launch: {msg}", flush=True)

    def running(self) -> bool:
        return bool(self.launcher_pid and alive(self.launcher_pid)) or bool(server_pids(self.port))

    def start(self, profile_args: list, profile_env: dict, store_gb: int, cap_mib: int, settings: dict | None = None,
              context: int | None = None) -> dict:
        """Starts the donor with the profile's arguments and env plus the computed store and cap; returns the start record.
        settings: the DeepSeek section's saved values (serve/donor_settings.py): its start arguments change the arguments, and its
        config keys are written into the donor's own config file (the launch block's CFG) before it starts."""
        from serve import donor_settings as DSET
        profile_args = DSET.donor_args(profile_args, settings)
        DSET.write_donor_config(self.env.get("CFG"), settings)
        if self.running() or self.health_ok():
            self.stop()                                    # a donor is up: its processes go first (exact PIDs)
        if self.health_ok():
            raise HandoffFailed("a donor answers on its port but was not started by this host: stop it, then the next step starts it")
        try:
            os.remove(self.info)
        except OSError:
            pass
        # a clean environment: the host's own variables (its EXE is the Qwen engine, its CFG_EXTRA is the host's) must not reach
        # the donor launcher, which reads EXE / CFG_EXTRA / EXTRA_ARGS / EXTRA_ENV from its environment (found 21 Dec: the donor started
        # with the Qwen binary)
        env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
        env.update(self.env)
        env["MEM_CAP_MIB"] = str(cap_mib)
        if context:                                        # the donor takes the host's context length (a saved --max-context setting still wins)
            env["DUO_DONOR_CONTEXT"] = str(int(context))
        args = list(profile_args)
        if self.hotlist:
            # the hot list of the last run(s): the engine reads it first and writes this run's counts into it at its end
            self._hot_start = read_bytes(self.hotlist)
            args = without_option(args, "--expert-profile") + ["--expert-profile", self.hotlist]
        env["EXTRA_ARGS"] = " ".join(args)
        ex = dict(profile_env)
        ex["DS4_STORE_GB"] = str(store_gb)
        env["EXTRA_ENV"] = ",".join(f"{k}={v}" for k, v in ex.items())
        t0 = time.perf_counter()
        logf = open(self.log, "a")
        try:
            p = subprocess.run(self.command, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            raise HandoffFailed(f"the donor launcher did not run ({type(e).__name__}: {e})") from None
        finally:
            logf.close()
        if p.returncode != 0:
            raise HandoffFailed(f"the donor launcher exited with {p.returncode}")
        try:
            with open(self.info) as f:
                self.launcher_pid = int(json.load(f)["pid"])
        except (OSError, ValueError, KeyError) as e:
            raise HandoffFailed(f"the donor launcher wrote no pid ({e})") from None
        # the server process is the launcher's descendant; the engine is the server's child
        deadline = time.time() + 30
        while time.time() < deadline and not self.server_pid:
            found = [x for x in server_pids(self.port) if x in descendants(self.launcher_pid)] or server_pids(self.port)
            self.server_pid = found[0] if found else None
            if not self.server_pid:
                time.sleep(0.5)
        self.engine_pids = descendants(self.server_pid) if self.server_pid else []
        # ready: the health answer carries the donor's model name (not a bare 200)
        deadline = time.time() + self.ready_timeout_s
        while time.time() < deadline:
            if self.health_ok():
                return {"launcher_pid": self.launcher_pid, "server_pid": self.server_pid, "engine_pids": self.engine_pids,
                        "store_gb": store_gb, "cap_mib": cap_mib, "start_s": round(time.perf_counter() - t0, 2)}
            if self.launcher_pid and not alive(self.launcher_pid) and not server_pids(self.port):
                self.stop()
                raise HandoffFailed(f"the donor exited before it answered (its log: {self.log})")
            time.sleep(2)
        self.stop()
        raise HandoffFailed(f"the donor did not answer with {self.health_model!r} within {self.ready_timeout_s:.0f} s")

    def stop(self) -> dict:
        """Stops the donor by its exact PIDs: the server, its engine children and the launcher; waits, then kills what is left."""
        table = proc_table()
        pids = []
        for p in ([self.server_pid] if self.server_pid else []) + server_pids(self.port):
            if p and p not in pids:
                pids.append(p)
                pids += [c for c in descendants(p, table) if c not in pids]
        if self.launcher_pid and alive(self.launcher_pid) and self.launcher_pid not in pids:
            pids.append(self.launcher_pid)
        for p in pids:
            _signal(p, signal.SIGTERM)
        t_end = time.time() + self.stop_wait_s
        while time.time() < t_end and any(alive(p) for p in pids):
            time.sleep(0.5)
        killed = [p for p in pids if alive(p)]
        for p in killed:
            _signal(p, signal.SIGKILL)
        self.launcher_pid, self.server_pid, self.engine_pids = None, None, []
        try:
            os.remove(self.info)
        except OSError:
            pass
        out = {"pids": pids, "killed": killed}
        if self.hotlist and self._hot_start is not None:
            # the engine is gone (its end-of-run save is in the file, or was not written): the next list is this one merged with the run
            out["hotlist"] = merge_hotlist_file(self.hotlist, self._hot_start)
        self._hot_start = None
        self._log(f"stopped pids {pids}" + (f", killed {killed}" if killed else ""))
        return out


def read_bytes(path: str) -> bytes:
    """The file's bytes, or b"" when there is none."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""


def without_option(args: list, name: str) -> list:
    """The argument list with `name VALUE` removed (every occurrence)."""
    out, i = [], 0
    while i < len(args):
        if args[i] == name:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def merge_hotlist(start: bytes, end: bytes) -> tuple[bytes, dict]:
    """The next start's hot list from the list the engine started with (start) and the list it ended with (end): both are the engine's
    expert profile (uint32 counts per layer and expert).  The history keeps the share of use it had before this run,
    H / (H + R) with H = sum(start) and R = sum(end - start), and the run's counts are added: a list that is used more follows the use,
    and an old habit fades as the new use piles up.  No factor is set by hand.  Anything that does not fit (a different size, a count
    that went down: the engine did not start from this list) is taken as this run's own list."""
    from array import array
    st = array("I")
    en = array("I")
    if len(end) == 0 or len(end) % st.itemsize:
        return start, {"history": 0, "run": 0, "entries": 0, "kept": True}
    en.frombytes(end)
    if not start:
        return end, {"history": 0, "run": int(sum(en)), "entries": len(en), "kept": False}
    st.frombytes(start)
    if len(st) != len(en) or any(e < s for s, e in zip(st, en)):
        return end, {"history": 0, "run": int(sum(en)), "entries": len(en), "kept": False}
    run = [e - s for s, e in zip(st, en)]
    h, r = sum(st), sum(run)
    if r == 0:
        return start, {"history": int(h), "run": 0, "entries": len(st), "kept": True}
    scale = h / (h + r) if h else 0.0
    cap = 0xFFFFFFFF
    merged = array("I", (min(cap, round(s * scale) + d) for s, d in zip(st, run)))
    return merged.tobytes(), {"history": int(h), "run": int(r), "entries": len(merged), "kept": False}


def merge_hotlist_file(path: str, start: bytes) -> dict:
    """Writes the merged hot list at path (a new file beside the old one, then renamed over it: never a partial file)."""
    end = read_bytes(path)
    nxt, info = merge_hotlist(start, end)
    if nxt and (nxt != end or not os.path.exists(path)):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(nxt)
        os.replace(tmp, path)
    return info


def _signal(pid: int, sig) -> None:
    try:
        os.kill(pid, sig)
    except OSError:
        pass
