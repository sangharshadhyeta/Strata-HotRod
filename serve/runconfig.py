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
import math
import os
import sys
from pathlib import Path

from serve import engine_switches

ROOT = Path(__file__).resolve().parents[1]
_top_k_cache: dict = {}      # abspath of the model file -> ((size, mtime_ns), top-k or None): one header read per file version


def _read_top_k(path: str):
    """<arch>.expert_used_count from the GGUF header (metadata only, tools/gguf_reader.py), arch from general.architecture;
    None when the file does not read or does not give it."""
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import gguf_reader
    try:
        gg = gguf_reader.GGUFFile(Path(path))
    except (OSError, ValueError, KeyError):
        return None
    arch = gg.metadata.get("general.architecture")
    k = gg.metadata.get(f"{arch}.expert_used_count") if isinstance(arch, str) else None
    return k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else None


def model_top_k(cfg: dict | None):
    """The loaded model's experts per token: the header of the config's "--native" file (relative to the config's "cwd", as the
    engine is started).  None when the config names no such file, the file does not read, or the header gives no top-k.  The
    engine prints no top-k and /props carries none, so the file is the only place it can be read.  The header is read once per
    (path, size, mtime_ns): a view() call does not re-open the model file."""
    args = (cfg or {}).get("args") or []
    if "--native" not in args or args.index("--native") + 1 >= len(args):
        return None
    key = os.path.abspath(os.path.join((cfg or {}).get("cwd") or ".", args[args.index("--native") + 1]))
    try:
        st = os.stat(key)
    except OSError:
        return None
    stamp = (st.st_size, st.st_mtime_ns)
    hit = _top_k_cache.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    k = _read_top_k(key)
    _top_k_cache[key] = (stamp, k)
    return k


# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args".
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context instead of answering 400"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}

# Limits and defaults the switches are built from.  Nothing else is typed into the page: the buttons, their words and the
# default shown in each help line come from these names and from the code they cite.
PARALLEL_MAX = 8        # serve/server.py: the batch window of an engine (kVerifyMaxT rows); a larger --batch is capped there
DEEPSEEK_SLOTS = 2      # src/dsv41/ds4_batch.hpp:15 kSlots: the DeepSeek engine refuses --batch above it (ds4_main.cpp:2536)
PARALLEL_DEFAULT = 1    # serve/server.py parallel_args: absent or 1 = one request at a time
CLIENT_TIMEOUT_S = 60.0   # serve/server.py: the default of "client_timeout_s" (seconds)
CLIENT_DEAD_S = 60.0      # serve/server.py: the default of "client_dead_s" (seconds; 0 = off)
KV_GROW_DEFAULT = True    # src/dsv41/ds4_model.hpp:44 (Options::kv_grow = true)
DSPARK_DEFAULT = "auto"   # src/dsv41/ds4_model.hpp:65 (dspark_auto = true; ds4_main.cpp:2466-2471 reads --dspark)
PICTURES_DEFAULT = "on"   # src/dsv41/ds4_model.hpp:78 (vision = true; ds4_main.cpp:2482 reads --vision)

# The words each engine reads, with the labels of the page.  The code that reads them: kv_grow ds4_main.cpp:2449-2450;
# dspark ds4_main.cpp:2466-2471 (on and off are offered; none and auto are not); pictures ds4_main.cpp:2482; drafting
# serve/server.py engine_args -> strata_control/drafting.py apply (MODES, DRAFTERS).
WORDS = {
    "kv_grow": [(True, "On"), (False, "Off")],
    "dspark": [("on", "On"), ("off", "Off")],
    "pictures": [("on", "On"), ("off", "Off")],
}

# The engine switches of the About page: buttons, not fields.  Each key takes one of its options, or None ("default"): the key is
# taken out of the config and the engine's own default applies.  "kind": "toggle" (a pure on/off: WORDS holds the on word first),
# "words" (fixed words, WORDS: a choice of three or more with the default), "count" (the batch: 2 up to the most the engine runs),
# "number" (a free number: min, min_open, off = 0 allowed).  "arch": the switch exists for that engine
# only (serve/server.py reads it there).  "flag": the switch is the engine option `flag` in "args" (the word after it), not a
# top-level key.  "restart": "reload" = the Reload button applies it; "full" = it is read when Strata starts.
SWITCHES = {
    "kv_grow": {"kind": "toggle", "arch": "deepseek41", "restart": "reload", "default": KV_GROW_DEFAULT,
                "help": "The conversation cache grows as a conversation grows."},
    "parallel": {"kind": "count", "restart": "reload", "default": PARALLEL_DEFAULT,
                 "help": "How many requests the engine decodes together (--batch). Works with a loop adapter loaded too: each "
                         "request keeps its own loop state."},
    "dspark": {"kind": "words", "flag": "--dspark", "arch": "deepseek41", "restart": "reload", "default": DSPARK_DEFAULT,
               "help": "DeepSeek's own drafter. A pack that holds no drafter tensors never drafts."},
    "pictures": {"kind": "toggle", "flag": "--vision", "arch": "deepseek41", "restart": "full", "default": PICTURES_DEFAULT,
                 "help": "Reads pictures with the engine's own tower; off refuses them."},
    "client_dead_s": {"kind": "number", "restart": "reload", "default": CLIENT_DEAD_S, "min": 0.0, "min_open": False, "off": True,
                      "help": "Seconds of silence from a client's machine before its request is cancelled; 0 (off) never cancels."},
    "client_timeout_s": {"kind": "number", "restart": "reload", "default": CLIENT_TIMEOUT_S, "min": 0.0, "min_open": True, "off": False,
                         "help": "Seconds a client may stop reading or sending before it is dropped."},
}
# the keys above the Reload button applies (the engine's start arguments and environment); every other key of EDITABLE is read
# when the server starts (it is labelled "full" on the page)
RELOAD_KEYS = {"vram_reserve_mib", "engine_silence_s", "effort_position"}
SPEC.update({k: ("argword", s["flag"]) if "flag" in s else "switch" for k, s in SWITCHES.items()})
for _key, _topic in (("kv_grow", "memory"), ("parallel", "serving"), ("dspark", "drafting"), ("pictures", "serving"),
                    ("client_dead_s", "serving"), ("client_timeout_s", "serving")):
    if _key in SWITCHES:
        SWITCHES[_key]["group"] = _topic
SWITCHES.update(engine_switches.switches())            # the engine's own settings (env and flags): rows of data
SPEC.update({k: ("engine", k) for k, s in SWITCHES.items() if "write" in s})


WORD_LABELS = {"auto:16384": "16K", "auto:32768": "32K"}   # dial labels short enough not to run into each other


def options_of(key: str, cfg: dict | None = None) -> list:
    """The buttons of a switch that has them, as (value, label): the engine's words; for the batch, 2 up to the most this engine
    runs (DeepSeek: DEEPSEEK_SLOTS, the others: PARALLEL_MAX), and the saved count when the file holds one beyond that."""
    s = SWITCHES[key]
    if "write" in s:
        if s["kind"] == "toggle":
            return [(True, "On"), (False, "Off")]
        if s["kind"] == "words":
            return [(v, s.get("labels", {}).get(v, WORD_LABELS.get(v, "Off" if v == "0" else str(v)))) for v in s["values"]]
        return []
    if s["kind"] in ("toggle", "words"):
        return WORDS[key]
    if s["kind"] != "count":
        return []
    cap = DEEPSEEK_SLOTS if (cfg or {}).get("arch") == "deepseek41" else PARALLEL_MAX
    out = [(n, f"{n} at once") for n in range(2, cap + 1)]
    saved = (cfg or {}).get("parallel")
    if isinstance(saved, int) and not isinstance(saved, bool) and saved >= 2 and saved > cap:
        out.append((saved, f"{saved} at once"))
    return out


def default_text(key: str) -> str:
    """What the default is, in words, from the switch's constant."""
    s = SWITCHES[key]
    d = s["default"]
    if s["kind"] == "count":
        return "one request at a time" if d == PARALLEL_DEFAULT else str(d)
    if "write" in s:
        if d is None:
            return "chosen by the engine"
        if isinstance(d, bool):
            return "on" if d else "off"
        return (str(int(d)) if d.is_integer() else f"{d:g}") if isinstance(d, float) else str(d)
    if s["kind"] == "number":
        return f"{d:g} s"
    if isinstance(d, bool):
        return "on" if d else "off"
    return str(d)


def default_label(key: str) -> str:
    """The default in a word or two, for a dial's detent (the help line keeps default_text in full)."""
    s = SWITCHES[key]
    if "write" in s and s["default"] is None:
        return "engine"
    return default_text(key)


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


def _engine_value(cfg: dict, key: str):
    """An engine setting as the page shows it (None: not set)."""
    s = SWITCHES[key]
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if s["write"] == "flag":
        if s["off_flag"] and s["off_flag"] in args:
            return False
        return True if s["on_flag"] in args else None
    if s["write"] == "arg":
        raw = _arg(cfg, key)
    else:
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
        raw = env.get(key)
    if raw is None or str(raw).strip() == "":
        return None
    raw = str(raw)
    if s["kind"] == "toggle":
        return raw != s["off"]
    if s["kind"] == "number":
        try:
            return float(raw)
        except ValueError:
            return None                                # "auto": the engine chooses
    return raw


def _engine_write(cfg: dict, key: str, v) -> None:
    """Set (or, v None, take out) an engine setting in the config being built."""
    s = SWITCHES[key]
    if s["write"] == "env":
        env = dict(cfg.get("env") or {})
        if v is None:
            env.pop(key, None)
        elif s["kind"] == "toggle":
            env[key] = s["on"] if v else s["off"]
        elif s["kind"] == "number":
            env[key] = str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else repr(float(v))
        else:
            env[key] = str(v)
        cfg["env"] = env
        return
    args = list(cfg.get("args") or [])
    if s["write"] == "flag":
        args = [a for a in args if a not in (s["on_flag"], s["off_flag"])]
        flag = None if v is None else s["on_flag"] if v else s["off_flag"]
        if flag:
            args.append(flag)
    else:
        text = None if v is None else str(int(v)) if s["kind"] == "number" and float(v).is_integer() else str(v)
        if key in args[:-1]:
            i = args.index(key)
            if text is None:
                del args[i:i + 2]
            else:
                args[i + 1] = text
        elif text is not None:
            args += [key, text]
    cfg["args"] = args


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "engine":
        return _engine_value(cfg, key)
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] in ("arg", "argword"):
        return _arg(cfg, kind[1])
    return cfg.get(key)


def reload_state(cfg: dict) -> dict:
    """The values POST /reload applies, as this config has them (a default written out counts as not set).  The page's
    Reload key is active when the saved file's differ from those the engine was started with."""
    keys = set(RELOAD_KEYS) | {k for k, s in SWITCHES.items() if s["restart"] == "reload" and applies(k, cfg)}
    out = {}
    for k in sorted(keys):
        if k in SPEC:
            v = value_of(cfg, k)
            out[k] = None if k in SWITCHES and v == SWITCHES[k]["default"] else v
    return out


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        out.append({"key": key, "value": value_of(cfg, key), "help": help_,
                    "kind": "number" if k in ("sampling", "arg", "int>=0", "num>=0") else k,
                    "restart": "reload" if key in RELOAD_KEYS else "full",
                    **({"choices": kind[1]} if k == "enum" else {})})
    switches = []
    for k, s in SWITCHES.items():
        if not applies(k, cfg):
            continue
        opts = options_of(k, cfg)
        v = value_of(cfg, k)
        if v == s["default"] and v not in [o for o, _ in opts] and s["kind"] != "toggle":
            v = None                                   # the engine's own default, written out (setup writes "auto" or "on")
        item = {"key": k, "kind": s["kind"], "value": v, "restart": s["restart"], "default": s["default"],
                "default_text": default_text(k), "default_label": default_label(k), "help": f"{s['help']} Default: {default_text(k)}.",
                "options": [[o, label] for o, label in opts]}
        item["group"] = s.get("group", "")
        if s.get("ranks"):                             # the loaded model's last rank (top-k - 1); the fallback when its file is not read
            item["rank_max"] = (model_top_k(cfg) or engine_switches.ROUTER_PICKS) - 1
        if "title" in s:
            item["title"] = s["title"]
            item["default_value"] = s["default"]
        if s["kind"] == "number":
            item.update({"min": s["min"], "min_open": s["min_open"], "off": s["off"], "off_value": s.get("off_value", 0), "default_value": s["default"],
                         "whole": bool(s.get("whole"))})
        switches.append(item)
    return {"file": Path(path).name, "keys": out, "switches": switches,
            "note": "Saved to the run config. Reload restarts the engine with it; a row marked full needs Strata to start again."}


def applies(key: str, cfg: dict) -> bool:
    """A switch that this engine reads (an arch-only switch is not offered for another model)."""
    arch = SWITCHES[key].get("arch")
    other = SWITCHES[key].get("not_arch")
    if other is not None and (cfg or {}).get("arch") == other:
        return False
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
        s = SWITCHES[key]
        if not applies(key, cfg):
            raise ValueError(f"{key} is for the {s['arch']} engine only")
        if s["kind"] == "text" and s.get("ranks"):    # the router's ranks, low-high
            parts = str(v).split("-")
            if not (len(parts) == 2 and all(p.strip().isdigit() for p in parts) and int(parts[0]) <= int(parts[1])):
                raise ValueError(f"{key}: expected two whole numbers as low-high, not {v!r}")
            return f"{int(parts[0])}-{int(parts[1])}"
        if s["kind"] == "text":                        # any other text (a path): empty takes it out
            return str(v).strip() or None
        if s["kind"] == "number" and s.get("whole") and v != int(v):
            raise ValueError(f"{key}: expected a whole number, not {v!r}")
        if s["kind"] == "number":                      # the same rule the server applies to the file's own value
            return float(_number(key, v, lo=s["min"], lo_open=s["min_open"], hi=s.get("max")))
        return _option(key, v, options_of(key, cfg))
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
    for k, v in checked.items():                       # a number typed that is the default: the key is taken out
        if k in SWITCHES and SWITCHES[k]["kind"] == "number" and v is not None and v == SWITCHES[k]["default"]:
            checked[k] = None
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "engine":
            _engine_write(new, key, v)
        elif isinstance(kind, tuple) and kind[0] == "sampling":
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
    os.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg


# The run config's "lora" key: LoRA adapters, [{"path": "...", "scale": 1.0}, ...].  Each one becomes one engine
# "--lora PATH:SCALE" (the engine splits on the last ':' only for a number, so a path with ':' stays whole).  The engine
# checks each adapter against the base model when it starts; this only checks the shape of the key.
LORA_KEYS = ("path", "scale")


def facts_args(cfg: dict) -> list[str]:
    try:
        from .facts_file import facts_args as _f
    except ImportError:   # run as a script
        from facts_file import facts_args as _f
    return _f(cfg)


def suffix_history_args(cfg: dict) -> list[str]:
    """The engine's "--suffix-history PATH": the file it keeps the tokens of every request in (the repeat drafter looks phrases up in it, and it is
    the tokens-only tier of the prompt cache).  Either setting saves tokens: the config's "suffix_history" names the file, and when it does not but
    "prompt_cache_path" is set, the file is "<prompt cache folder>.tokens" ("token_history": false turns that off).  "suffix_history_tokens" is
    how many tokens it keeps (default 500,000, about 64 bytes of RAM each = 32 MiB)."""
    p = cfg.get("suffix_history")
    if p is not None and p != "" and (not isinstance(p, str) or not p.strip()):
        raise ValueError('"suffix_history" must be the path of a history file (a string)')
    try:
        from .token_history import history_path_for
    except ImportError:   # run as a script
        from token_history import history_path_for
    path = history_path_for(cfg)
    if path is None:
        return []
    out = ["--suffix-history", path]
    n = cfg.get("suffix_history_tokens")
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 4096:
            raise ValueError('"suffix_history_tokens" must be a whole number, 4096 or more')
        out += ["--suffix-history-tokens", str(n)]
    return out


def ple_patch_args(cfg: dict) -> list[str]:
    """The run config's "ple_patch" key: the path of a patch over the n-gram (PLE) table, one engine "--ple-patch PATH".  The
    engine checks it against the table when it starts (row width, row count, checksum); this only checks the shape of the key."""
    p = cfg.get("ple_patch")
    if p is None or p == "":
        return []
    if not isinstance(p, str) or not p.strip():
        raise ValueError('"ple_patch" must be the path of a patch file (a string)')
    return ["--ple-patch", p]


def lora_args(cfg: dict) -> list[str]:
    """The engine arguments for the config's "lora" list (none when the key is absent or empty).  ValueError for a
    malformed entry, named by its position, so a typo never starts an engine without its adapter."""
    items = cfg.get("lora")
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError('"lora" must be a list of {"path": ..., "scale": ...} objects')
    out: list[str] = []
    for i, it in enumerate(items):
        where = f'"lora" entry {i + 1}'
        if not isinstance(it, dict):
            raise ValueError(f"{where} must be an object with a path and an optional scale")
        extra = sorted(set(it) - set(LORA_KEYS))
        if extra:
            raise ValueError(f"{where} has keys this engine does not read: {', '.join(extra)}")
        path = it.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f'{where} needs a "path" (the adapter folder or file)')
        scale = it.get("scale", 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
            raise ValueError(f'{where}: "scale" must be a finite number, 0 or more')
        out += ["--lora", f"{path}:{float(scale)!r}"]
    return out
