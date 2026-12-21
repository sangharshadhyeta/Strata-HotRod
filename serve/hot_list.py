"""Fast reload of the resident engine: the hot list it leaves behind at unload, and the RAM budget a reload starts with.

A reload used to read the whole RAM tier of the experts (every expert the engine keeps in RAM, about 11 GiB for Qwen)
before the first answer, at the drive's speed.  What the first answer needs is the GPU's expert set (the engine fills it
from RAM at start, in well under a second) plus the dense weights, and the rest of the RAM tier is only the next most
used experts.  So:

  * at unload (StrataEngine.unload) the GPU expert set the engine just used is written to reload-hot.json, next to the
    usage profile the engine saves at the same moment (that profile is the ranking; it is never overwritten here);
  * at the next start the RAM budget is that set's size (--resident-budget-gib, an engine switch that copies the hottest
    N GiB into RAM and reads the rest from the model file on demand), so the first answer waits for the set only.

Nothing here is a fixed number: the size comes from the engine's own start line ("expert cache N slots, X GiB of VRAM")
and is written on every start.  "fast_reload": true in the run config turns the budget on. It is OFF by default: the reload from the NVMe copy was measured at 11.6 s without it, and the resident budget slowed Qwen to 5-8 tok/s for minutes after a RAM release in an earlier test (21 Dec).
"""
from __future__ import annotations

import json
import math
import os
import time

HOT_FILE = "reload-hot.json"
BUDGET_FLAGS = ("--resident-budget-gib", "--resident-experts", "--mmap-experts")


def _value(args: list, flag: str) -> str | None:
    if flag in args and args.index(flag) + 1 < len(args):
        return str(args[args.index(flag) + 1])
    return None


def hot_path(args: list) -> str | None:
    """reload-hot.json beside the profile the engine saves (the learned directory of this pack)."""
    prof = _value(args, "--expert-profile-save") or _value(args, "--expert-profile")
    return os.path.join(os.path.dirname(os.path.abspath(prof)), HOT_FILE) if prof else None


def _engine_figures(log_path: str | None) -> dict:
    """The VRAM expert set and the RAM tier of the engine's last start, from its log's tail (64 MiB is more than one
    start writes near its end; a start that is older than that keeps the file written at its own unload)."""
    out: dict = {}
    if not log_path:
        return out
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            f.seek(max(0, size - (64 << 20)))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return out
    for line in text.splitlines():
        if "expert cache " in line and " slots, " in line and " GiB of VRAM" in line:
            rest = line.split("expert cache ", 1)[1]
            try:
                out["vram_slots"] = int(rest.split()[0])
                out["vram_gib"] = float(rest.split(" slots, ", 1)[1].split()[0])
            except (ValueError, IndexError):
                pass
        elif "loaded " in line and " GiB at " in line and "expert" not in line:
            try:
                out["ram_gib"] = float(line.split("loaded ", 1)[1].split()[0])
            except (ValueError, IndexError):
                pass
    return out if "vram_gib" in out else {}


def save_at_unload(args: list, log_path: str | None) -> dict | None:
    """Write the hot list of the engine that is being stopped.  Returns what was written (None: no figures in the log,
    so the file of an earlier start stays as it is)."""
    path = hot_path(args)
    figs = _engine_figures(log_path)
    if not path or not figs:
        return None
    figs.update({"saved_at": round(time.time(), 1), "profile": os.path.basename(_value(args, "--expert-profile-save") or "")})
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(figs, f, indent=1)
    os.replace(tmp, path)
    return figs


def start_args(cfg: dict, args: list) -> list:
    """The engine's arguments with the reload budget: the hot list's VRAM set in GiB (rounded up to 0.01), unless the
    run config switches it off or the args already choose the RAM tier themselves."""
    if cfg.get("fast_reload") is not True or any(f in args for f in BUDGET_FLAGS):
        return args
    path = hot_path(args)
    if not path or not os.path.isfile(path):
        return args
    try:
        with open(path, encoding="utf-8") as f:
            gib = float(json.load(f)["vram_gib"])
    except (OSError, ValueError, KeyError, TypeError):
        return args
    if not gib > 0:
        return args
    return list(args) + ["--resident-budget-gib", f"{math.ceil(gib * 100) / 100:.2f}"]
