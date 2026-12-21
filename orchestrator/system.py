"""Machine facts and process control for the orchestrator (no text matching: processes are found by their ids)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time


def meminfo_mib() -> dict:
    out = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                out[key] = int(rest.split()[0]) // 1024
    return out


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def children(pid: int) -> list:
    try:
        with open(f"/proc/{pid}/task/{pid}/children", encoding="ascii") as f:
            return [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        return []


def tree(pid: int) -> list:
    """The process and all its descendants (ids), parents first."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop(0)
        if os.path.isdir(f"/proc/{p}"):
            out.append(p)
            todo += children(p)
    return out


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def stop_tree(pid: int, unit: str | None, wait_s: float) -> bool:
    """SIGTERM to the whole tree (the engine saves its state on TERM), then the scope is stopped. True when all are gone."""
    pids = tree(pid)
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    t0 = time.monotonic()
    while any(alive(p) for p in pids) and time.monotonic() - t0 < wait_s:
        time.sleep(0.2)
    if unit:
        subprocess.run(["systemctl", "stop", f"{unit}.scope"], capture_output=True, timeout=120)
    return not any(alive(p) for p in pids)
