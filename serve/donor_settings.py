"""serve/donor_settings.py - the DeepSeek donor's own settings the About page writes (the Model settings block of its section).

Two places, one writer:
- the donor's own config keys (DeepSeek's serve/runconfig.py EDITABLE table, Strata-ds ds-v41, read only): stored in the host run config
  under "sequential"."donor_settings" and written into the donor's own config file (the launch block's CFG) at its next start;
- the step's host-side knobs (the sampling of the donor's requests, the step cap and window), stored where the step mode reads them
  ("sequential".donor_sampling and "sequential".step), applied at the next hand-off;
- the donor's start arguments (--max-context, --no-expert-cache, --vram-reserve-mib), applied at the donor's next start.

A value of null takes the key out (the donor's own default applies).  Every key is whitelisted here; anything else is refused.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

STORE = "donor_settings"

# name: (kind, where, path, options).  kind: num, bool, enum, text, arg (a start argument), int (a start argument's value)
# where: "config" (the donor's own config file, nested by path), "host" (sequential.<path>), "args" (the donor's start arguments)
DONOR_CONFIG = [
    ("sampling.temperature", "num", ("sampling", "temperature"), {"min": 0.0}),
    ("sampling.top_p", "num", ("sampling", "top_p"), {"min_open": 0.0, "max": 1.0}),
    ("sampling.top_k", "num", ("sampling", "top_k"), {"min": 1, "max": 64, "whole": True}),
    ("sampling.min_p", "num", ("sampling", "min_p"), {"min": 0.0, "max": 1.0}),
    ("reasoning_budget_tokens", "num", ("reasoning_budget_tokens",), {"min": 0, "whole": True}),
    ("fit_max_tokens", "bool", ("fit_max_tokens",), {}),
    ("anthropic_thinking", "enum", ("anthropic_thinking",), {"choices": ["model", "on_request"]}),
    ("effort_position", "enum", ("effort_position",), {"choices": ["start", "end"]}),
    ("aliases", "text", ("aliases",), {}),
    ("idle_unload_s", "num", ("idle_unload_s",), {"min": 0.0}),
    ("mtp", "bool", ("mtp",), {}),
    ("lazy_load", "bool", ("lazy_load",), {}),
    ("engine_silence_s", "num", ("engine_silence_s",), {"min": 0.0}),
    ("api_monitor", "bool", ("api_monitor",), {}),
    ("open_browser", "bool", ("open_browser",), {}),
]
# the donor's start arguments: the profile's args, changed by these
DONOR_ARGS = [
    ("vram_reserve_mib", "int", "--vram-reserve-mib", {"min": 0, "whole": True}),
    ("max_context", "int", "--max-context", {"min": 1, "whole": True}),
    ("no_expert_cache", "flag", "--no-expert-cache", {}),
]
# the step's host-side knobs (where the step mode reads them)
HOST = [
    ("donor_sampling.temperature", "num", ("donor_sampling", "temperature"), {"min": 0.0}),
    ("donor_sampling.top_p", "num", ("donor_sampling", "top_p"), {"min_open": 0.0, "max": 1.0}),
    ("donor_sampling.min_p", "num", ("donor_sampling", "min_p"), {"min": 0.0, "max": 1.0}),
    ("step.cap", "num", ("step", "cap"), {"min": 1, "whole": True}),
    ("step.win", "num", ("step", "win"), {"min": 1, "whole": True}),
]
KNOWN = {n for n, *_ in DONOR_CONFIG} | {n for n, *_ in DONOR_ARGS} | {n for n, *_ in HOST}


def _num(name: str, v, o: dict):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name}: a number")
    if o.get("whole") and float(v) != int(v):
        raise ValueError(f"{name}: a whole number")
    if "min" in o and v < o["min"]:
        raise ValueError(f"{name}: at least {o['min']}")
    if "min_open" in o and v <= o["min_open"]:
        raise ValueError(f"{name}: above {o['min_open']}")
    if "max" in o and v > o["max"]:
        raise ValueError(f"{name}: at most {o['max']}")
    return int(v) if o.get("whole") else float(v)


def coerce(name: str, kind: str, opts: dict, v):
    """The checked value of one setting (None: take the key out).  ValueError with the reason."""
    if v is None:
        return None
    if kind == "num":
        return _num(name, v, opts)
    if kind == "int":
        return _num(name, v, opts)
    if kind == "bool" or kind == "flag":
        if not isinstance(v, bool):
            raise ValueError(f"{name}: true or false")
        return v
    if kind == "enum":
        if v not in opts["choices"]:
            raise ValueError(f"{name}: one of {', '.join(opts['choices'])}")
        return v
    if kind == "text":
        if not isinstance(v, str) or len(v) > 400:
            raise ValueError(f"{name}: text")
        return v.strip() or None
    raise ValueError(f"{name}: unknown kind")


def check(changes) -> dict:
    """Every whitelisted change checked at once: {name: checked value}.  ValueError for an unknown name or a bad value."""
    if not isinstance(changes, dict):
        raise ValueError("set: an object of setting names and values")
    out = {}
    table = {n: (k, o) for n, k, _p, o in DONOR_CONFIG}
    table.update({n: (k, o) for n, k, _f, o in DONOR_ARGS})
    table.update({n: (k, o) for n, k, _p, o in HOST})
    for name, v in changes.items():
        if name not in table:
            raise ValueError(f"{name}: not a DeepSeek setting of this page")
        kind, opts = table[name]
        out[name] = coerce(name, kind, opts, v)
    return out


def view(cfg: dict) -> list[dict]:
    """The settings as the page shows them: the saved value (None: the donor's default) with its kind and help."""
    seq = cfg.get("sequential") if isinstance(cfg.get("sequential"), dict) else {}
    saved = seq.get(STORE) if isinstance(seq.get(STORE), dict) else {}
    rows = []
    for name, kind, _p, opts in DONOR_CONFIG:
        rows.append({"key": name, "kind": kind, "value": saved.get(name), "where": "config", **_choices(opts)})
    for name, kind, flag, opts in DONOR_ARGS:
        rows.append({"key": name, "kind": "bool" if kind == "flag" else "number", "value": saved.get(name), "where": "args",
                     "flag": flag, **_choices(opts)})
    for name, kind, path, opts in HOST:
        cur = seq
        for part in path:
            cur = cur.get(part) if isinstance(cur, dict) else None
        rows.append({"key": name, "kind": kind, "value": cur, "where": "host", **_choices(opts)})
    return rows


def _choices(opts: dict) -> dict:
    return {"choices": opts["choices"]} if "choices" in opts else {}


def apply_host(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The run config with the checked changes put in (a copy).  Returns (new config, the names that changed)."""
    new = json.loads(json.dumps(cfg))
    seq = new.get("sequential")
    if not isinstance(seq, dict):
        raise ValueError('the run config has no "sequential" object (the donor is not configured)')
    store = seq.setdefault(STORE, {})
    changed = []
    for name, v in changes.items():
        if name in {n for n, *_ in DONOR_CONFIG} | {n for n, *_ in DONOR_ARGS}:
            before = store.get(name)
            if v is None:
                store.pop(name, None)
            else:
                store[name] = v
            if before != v:
                changed.append(name)
        else:
            path = next(p for n, _k, p, _o in HOST if n == name)
            cur = seq
            for part in path[:-1]:
                cur = cur.setdefault(part, {})
            before = cur.get(path[-1])
            if v is None:
                cur.pop(path[-1], None)
            else:
                cur[path[-1]] = v
            if before != v:
                changed.append(name)
    if not store:
        seq.pop(STORE, None)
    return new, changed


def donor_args(profile_args: list, settings: dict | None) -> list:
    """The donor's start arguments with the saved ones put in: --max-context N, --no-expert-cache, --vram-reserve-mib N."""
    args = [str(x) for x in profile_args]
    s = settings or {}
    for name, kind, flag, _o in DONOR_ARGS:
        v = s.get(name)
        if kind == "flag":
            if v is True and flag not in args:
                args.append(flag)
            if v is False and flag in args:
                args.remove(flag)
            continue
        if v is None:
            continue
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args):
                args[i + 1] = str(v)
                continue
        args += [flag, str(v)]
    return args


def write_donor_config(path: str, settings: dict | None) -> bool:
    """The donor's own config file with the saved DeepSeek keys put in (nested by path), written whole and atomically (the earlier
    one kept as <name>.bak).  True when it wrote; False when there is nothing to put in or no file is named."""
    if not path or not settings:
        return False
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    for name, kind, where_path, _o in DONOR_CONFIG:
        if name not in settings:
            continue
        v = settings[name]
        cur = cfg
        for part in where_path[:-1]:
            cur = cur.setdefault(part, {})
        if v is None:
            cur.pop(where_path[-1], None)
        else:
            cur[where_path[-1]] = v
    bak = p.with_name(p.name + ".bak")
    bak.write_bytes(p.read_bytes())
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return True
