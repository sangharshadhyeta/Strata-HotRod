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
    ("step.think_on_handoff", "bool", ("step", "think_on_handoff"), {}),
    ("step.fast_level", "num", ("step", "fast_level"), {"min_open": 0.0, "max": 1.0}),
    ("step.fast_chunks", "num", ("step", "fast_chunks"), {"min": 1, "whole": True}),
    ("step.fast_chars", "num", ("step", "fast_chars"), {"min": 1, "whole": True}),
    ("step.pair_copies", "num", ("step", "pair_copies"), {"min": 2, "whole": True}),
    ("step.pair_window", "num", ("step", "pair_window"), {"min": 4, "whole": True}),
    ("step.line_copies", "num", ("step", "line_copies"), {"min": 2, "whole": True}),
    ("step.line_window", "num", ("step", "line_window"), {"min": 2, "whole": True}),
    ("step.fast_lines", "num", ("step", "fast_lines"), {"min": 1, "whole": True}),
    ("step.fast_copies", "num", ("step", "fast_copies"), {"min": 2, "whole": True}),
    ("step.cut_level", "num", ("step", "cut_level"), {"min_open": 0.0, "max": 1.0}),
    ("step.prev_step_chars", "num", ("step", "prev_step_chars"), {"min": 0, "whole": True}),
    ("step.answer_after_handoff", "bool", ("step", "answer_after_handoff"), {}),
    ("step.fast_exact", "bool", ("step", "fast_exact"), {}),
    ("step.end_on_second_loop", "bool", ("step", "end_on_second_loop"), {}),
    ("step.compact_on_second_loop", "bool", ("step", "compact_on_second_loop"), {}),
    ("step.max_handoffs", "num", ("step", "max_handoffs"), {"min": 1, "whole": True}),
    ("step.later_cap_factor", "num", ("step", "later_cap_factor"), {"min": 1}),
    ("step.donor_completes_from", "num", ("step", "donor_completes_from"), {"min": 0, "whole": True}),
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
        rows.append({"key": name, "kind": PAGE_KIND.get(kind, kind), "value": saved.get(name), "where": "config", "help": HELP[name], **_choices(opts)})
    for name, kind, flag, opts in DONOR_ARGS:
        rows.append({"key": name, "kind": PAGE_KIND.get(kind, kind), "value": saved.get(name), "where": "args", "help": HELP[name],
                     "flag": flag, **_choices(opts)})
    for name, kind, path, opts in HOST:
        cur = seq
        for part in path:
            cur = cur.get(part) if isinstance(cur, dict) else None
        rows.append({"key": name, "kind": PAGE_KIND.get(kind, kind), "value": cur, "where": "host", "help": HELP[name], **_choices(opts)})
    return rows


# the help line of each row (DeepSeek's own table's wording where it has one; the step's own rows say what they do)
HELP = {
    "sampling.temperature": "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)",
    "sampling.top_p": "Default top_p for requests that send none",
    "sampling.top_k": "Default top_k for requests that send none (1-64)",
    "sampling.min_p": "Default min_p for requests that send none",
    "reasoning_budget_tokens": "Cap the thinking of every request at this many tokens (0 or empty: no cap)",
    "fit_max_tokens": "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp",
    "anthropic_thinking": "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)",
    "effort_position": "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)",
    "aliases": "Other model names the donor lists and answers to (comma-separated)",
    "idle_unload_s": "Unload the donor after this many seconds without requests (0 or empty: never)",
    "mtp": "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); empty or on: as installed",
    "lazy_load": "Start without loading the model; the first request loads it (text only)",
    "engine_silence_s": "End a request when the engine says nothing for this long (default 300 s, 0 = wait)",
    "api_monitor": "Keep the last 100 requests' prompts and answers in memory for /api-monitor",
    "open_browser": "Open the chat page in the browser when the model is ready",
    "vram_reserve_mib": "VRAM in MiB the donor leaves free for other programs (the donor's default 700)",
    "max_context": "The donor's context window in tokens (its start argument --max-context)",
    "no_expert_cache": "Keep every expert on the card: no moves between card and CPU memory (its start argument --no-expert-cache)",
    "donor_sampling.temperature": "The donor's sampling temperature for a request that sends none (0 = greedy); applies at the next hand-off",
    "donor_sampling.top_p": "The donor's nucleus sampling top_p for a request that sends none (above 0, at most 1); applies at the next hand-off",
    "donor_sampling.min_p": "The donor's min_p for a request that sends none (0 to 1); applies at the next hand-off",
    "step.cap": "Step mode: the donor's answer budget per step, in tokens (the relay's CAP); applies at the next hand-off",
    "step.win": "Step mode: the donor's step rule window, in tokens (the relay's WIN); applies at the next hand-off",
    "step.later_cap_factor": "Step mode: from the 2nd hand-off on the donor's part is this many times the step cap (default 2): a loop that came back gets the donor more room before the hand-back; applies at the next hand-off",
    "step.donor_completes_from": "Step mode: from this hand-off on (default 3) the donor completes the reply to its own end and there is no hand-back; 0 = never; applies at the next hand-off",
    "step.fast_level": "Step mode: the fast repeat path fires when the share of a chunk's 6-word runs seen earlier is above this (default 0.9, near-exact copies; the reference streams never went above 0.23)",
    "step.fast_chunks": "Step mode: the fast repeat path fires after this many complete chunks in a row above step.fast_level (default 3)",
    "step.fast_lines": "Step mode: the longest block of lines the short-loop path looks for (default 6)",
    "step.fast_copies": "Step mode: the short-loop path fires when the last block of lines is written this many times in a row, exactly (default 4)",
    "step.line_copies": "Step mode: a loop when one line is written this many times within step.line_window lines, other text between (default 5)",
    "step.line_window": "Step mode: the number of last non-blank lines step.line_copies is counted in (default 24)",
    "step.pair_copies": "Step mode: a loop when two different lines are each written this many times within step.pair_window lines (default 3)",
    "step.pair_window": "Step mode: the number of last non-blank lines step.pair_copies is counted in (default 16)",
    "step.fast_chars": "Step mode: the size in characters of the fast repeat path's chunks (default 250: three of them catch a short loop after about 1000 characters)",
    "step.cut_level": "Step mode: once the trigger fired, the repetition is cut back over every chunk whose share is above this (default 0.5)",
    "step.prev_step_chars": "Step mode: DeepSeek also gets the step before this reply (tool call and result); each part keeps at most its last this many characters (default 15000; 0 = your message only)",
    "step.fast_exact": "Step mode: the fast method takes only copies back to back, with nothing different between them: the block rule (step.fast_lines, step.fast_copies) and the same inside one line. The two-line rule (step.pair_copies, step.pair_window) stays on with it. Off brings back the one-line and repeated-share rules too (default on)",
    "step.answer_after_handoff": "Step mode: after the donor's part the host does not think on: its thinking is closed (the server's own thinking budget) and it writes the answer (default on, so a loop in the thinking cannot start again); off = it continues the thinking",
    "step.compact_on_second_loop": "Step mode: when that ends a reply for a client with tools, ask it to compact its conversation (default off: compacting did not stop a loop that both models were in)",
    "step.end_on_second_loop": "Step mode: a continuation that repeats itself again after a hand-off ends the reply there (default off: it hands over again, up to the most hand-offs)",
    "step.max_handoffs": "Step mode: the most hand-offs in one reply (the first part's trigger, then each continuation's: a continuation that repeats itself again hands over again); 1 = one hand-off (default 5); after the last one a reply that repeats itself again ends there instead of running to the limit; applies at the next hand-off",
    "step.think_on_handoff": "Step mode: the donor and the host's continuation keep the thinking state of the first part (default: when the text so far is the host's thinking, the donor completes the thinking and the host carries on from where the donor left it). Off forces thinking off for both: the text then sits in the answer position; applies at the next hand-off",
}
PAGE_KIND = {"num": "number", "int": "number", "flag": "bool"}   # the kinds the page's Model settings rows draw (app.js cfgField)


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
