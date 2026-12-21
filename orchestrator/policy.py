"""Eviction policy of the orchestrator (orchestrator/front.py).

A pure function: no I/O.  The inputs are measured numbers only: MemTotal and MemAvailable from /proc/meminfo (MiB), the
footprints file (orchestrator/footprints.json), and the state of the two models.  The front calls decide() again after each
action, with fresh numbers, until the answer is "nothing" (or "refuse").
"""
from __future__ import annotations

MIN_STORE_GB = 1


def headroom_mib(mem_total_mib: int, fp: dict) -> float:
    return fp["headroom_fraction"] * mem_total_mib


def donor_store_gb(mem_avail_mib: int, mem_total_mib: int, fp: dict):
    """The donor's RAM store in whole GB: what is free after the OS headroom and the donor's fixed memory (shared + other).
    None when that is less than MIN_STORE_GB."""
    d = fp["donor"]
    store_mib = mem_avail_mib - headroom_mib(mem_total_mib, fp) - d["shared_mib"] - d["other_mib"]
    gb = int(store_mib // 1024) if store_mib > 0 else 0
    return gb if gb >= MIN_STORE_GB else None


def donor_cap_mib(mem_avail_mib: int, mem_total_mib: int, fp: dict) -> int:
    """The donor process's cgroup cap: all memory that is free minus the OS headroom."""
    return int(mem_avail_mib - headroom_mib(mem_total_mib, fp))


def _act(action: str, reason: str, **extra) -> dict:
    out = {"action": action, "reason": reason, "store_gb": None, "cap_mib": None}
    out.update(extra)
    return out


def decide(want: str, qwen_loaded: bool, donor_up: bool, donor_store_gb_running, mem_avail_mib: int,
           mem_total_mib: int, fp: dict) -> dict:
    """want: "qwen" (the donor must not run), "donor" (the donor answers, Qwen must be out), "auto" (a hand-off may
    start the donor: the same rules as "donor" at the moment of the hand-off).
    Returns {"action": "nothing" | "evict_qwen" | "evict_donor" | "start_donor" | "refuse", "store_gb", "cap_mib", "reason"}.
    A donor the front started keeps its store (the store is sized once at its start, as the engine does); a donor that
    runs without a recorded store is restarted with the computed one."""
    if want not in ("qwen", "donor", "auto"):
        raise ValueError(f"want must be qwen, donor or auto, not {want!r}")
    if want == "qwen":
        if donor_up:
            return _act("evict_donor", "Qwen only: the donor must not hold the machine")
        return _act("nothing", "Qwen only: the donor is not running")
    if donor_up and qwen_loaded:
        return _act("evict_qwen", "the donor is up beside a loaded Qwen: Qwen goes out")
    if donor_up:
        if donor_store_gb_running is not None:
            return _act("nothing", "the donor is up with its store", store_gb=donor_store_gb_running)
        return _act("evict_donor", "the donor is up without a recorded store: restart it with the computed store")
    if qwen_loaded:
        return _act("evict_qwen", "the donor starts: Qwen goes out first")
    store = donor_store_gb(mem_avail_mib, mem_total_mib, fp)
    if store is None:
        return _act("refuse", f"not enough free memory for the donor (MemAvailable {mem_avail_mib} MiB)")
    return _act("start_donor", "the donor starts with the store computed from the free memory", store_gb=store,
                cap_mib=donor_cap_mib(mem_avail_mib, mem_total_mib, fp))
