"""serve/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from Strata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  The server reads the config when it starts: the rows marked
"reload" (RELOAD_KEYS, and the engine switches of SWITCHES that say so) are used when POST /reload restarts the engine
(the About page's Reload button); the others, marked "full", need Strata to start again.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from strata_control import user_args
from strata_control import atomic as _atomic_mod

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args".
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("mtp", "bool", "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); "
                    "empty or on: as installed"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}

# The engine switches of the About page: buttons, not fields.  Each key takes one of its options, or None ("default"): the key is
# taken out of the config and the engine's own default applies.  "arch": the switch exists for that engine only (serve/server.py
# reads it there).  "flag": the switch is the engine option `flag` in "args" (its value is the word after it), not a top-level key.
# "restart": "reload" = the Reload button applies it; "full" = it is read when Strata starts, so it needs a full restart.
SWITCHES = {
    "kv_grow": {"options": [(True, "On"), (False, "Off")], "arch": "deepseek41", "restart": "reload",
                "help": "Elastic K/V: the cache grows as a conversation grows. Default: on."},
    "parallel": {"options": [(2, "2 at once"), (4, "4 at once")], "restart": "reload",
                 "help": "How many requests the engine decodes together (--batch). Default: one at a time."},
    "drafting": {"options": [("mtp", "MTP"), ("dflash2", "DFlash2"), ("off", "Off")], "restart": "reload",
                 "help": "Which drafter guesses ahead. Default: auto, which is MTP on every card measured so far."},
    "pictures": {"flag": "--vision", "options": [("on", "On"), ("off", "Off")], "arch": "deepseek41", "restart": "full",
                 "help": "Reads pictures with the engine's own tower; off refuses them. Default: on. Needs a full restart."},
    "client_dead_s": {"options": [(0, "Off"), (300, "5 min")], "restart": "reload",
                      "help": "Seconds of silence from a client's machine before its request is cancelled. Default: 60 s; off never cancels."},
    "client_timeout_s": {"options": [(120, "2 min"), (300, "5 min")], "restart": "reload",
                         "help": "Seconds a client may stop reading or sending before it is dropped. Default: 60 s."},
}
# the keys above the Reload button applies (the engine's start arguments and environment); every other key of EDITABLE is read
# when the server starts (it is labelled "full" on the page)
RELOAD_KEYS = {"mtp", "vram_reserve_mib", "engine_silence_s", "effort_position"}
SPEC.update({k: ("argword", s["flag"]) if "flag" in s else "switch" for k, s in SWITCHES.items()})


def _option(key: str, v, options) -> object:
    """The option `v` names (a bool only matches a bool: 0 is not False), or a ValueError listing them."""
    for value, _ in options:
        if v == value and isinstance(v, bool) == isinstance(value, bool):
            return value
    raise ValueError(f"{key}: expected default (null) or one of {', '.join(str(x) for x, _ in options)}, not {v!r}")


def _arg(cfg: dict, flag: str):
    a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if flag in a[:-1]:
        v = str(a[a.index(flag) + 1])
        return int(v) if v.isdigit() else v
    return None


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] in ("arg", "argword"):
        return _arg(cfg, kind[1])
    return cfg.get(key)


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        out.append({"key": key, "value": value_of(cfg, key), "help": help_,
                    "kind": "number" if k in ("sampling", "arg", "int>=0", "num>=0") else k,
                    "restart": "reload" if key in RELOAD_KEYS else "full",
                    **({"choices": kind[1]} if k == "enum" else {})})
    switches = [{"key": k, "value": value_of(cfg, k), "help": s["help"], "restart": s["restart"],
                 "options": [[v, label] for v, label in s["options"]]}
                for k, s in SWITCHES.items() if applies(k, cfg)]
    return {"file": Path(path).name, "keys": out, "switches": switches,
            "note": "Saved to the run config. Reload restarts the engine with it; a row marked full needs Strata to start again."}


def applies(key: str, cfg: dict) -> bool:
    """A switch that this engine reads (an arch-only switch is not offered for another model)."""
    arch = SWITCHES[key].get("arch")
    return arch is None or (cfg or {}).get("arch") == arch


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    if key in SWITCHES:
        if not applies(key, cfg):
            raise ValueError(f"{key} is for the {SWITCHES[key]['arch']} engine only")
        return _option(key, v, SWITCHES[key]["options"])
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        if key == "lazy_load" and v and cfg.get("vision"):
            raise ValueError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=1, hi=64)


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new["sampling"] = s
            else:
                new.pop("sampling", None)
        elif isinstance(kind, tuple) and kind[0] in ("arg", "argword"):
            a = list(new.get("args") or [])
            flag = kind[1]
            if flag in a[:-1]:
                i = a.index(flag)
                if v is None:
                    del a[i:i + 2]
                else:
                    a[i + 1] = str(v)
            elif v is not None:
                a += [flag, str(v)]
            new["args"] = a
            mine = user_args.set_flag(user_args.capture(new), flag, v)   # a value set here is the person's: it survives setup and the app
            if mine:
                new[user_args.USER_KEY] = mine
            else:
                new.pop(user_args.USER_KEY, None)
            if user_args.WRITTEN_KEY in new:
                new[user_args.WRITTEN_KEY] = list(a)
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def _open_private(path: Path, text: bool):
    """A file that may hold the API key (S-02): created 0600 rather than with the umask, and truncated only after its mode
    is set, so a file that already exists (an old .bak with 0644) is private too.  Windows ignores the mode."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.chmod(path, 0o600)
    os.ftruncate(fd, 0)
    return os.fdopen(fd, "w", encoding="utf-8") if text else os.fdopen(fd, "wb")


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    data = path.read_bytes()                   # read first, as copyfile did: a missing config writes no .bak
    with _open_private(bak, text=False) as f:
        f.write(data)
    tmp = path.with_name(path.name + ".tmp")
    with _open_private(tmp, text=True) as f:
        f.write(json.dumps(cfg, indent=1))
    _atomic_mod.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
