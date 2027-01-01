"""serve/qdh_fit.py - leave out the donor rows whose translation maps fit too poorly (About page: the two fit cutoffs).

Beside a row spec `<spec>` a file `<spec>.fit.json` may give each host layer's held-out fit of its two maps:
{"<host layer>": {"fwd": 0.345, "ret": 0.305}, ...}.  A row runs only when both are at or above their cutoffs.  The kept rows are
written to `<spec>.cut` and the engine is pointed at that.  Without the fit file the spec is used as it is; a row the file does not
name is kept (nothing was measured for it)."""
from __future__ import annotations

import json
import os

CUTOFFS = {"fwd": "STRATA_QDH_MIN_FWD_FIT", "ret": "STRATA_QDH_MIN_RET_FIT"}
DEFAULT_CUTOFF = 0.15          # the user's chosen default for both (set on the About page)


def _blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = [[]]
    for line in text.splitlines():
        if line.split() == ["row"]:
            blocks.append([])
        else:
            blocks[-1].append(line)
    return blocks


def _host_layer(block: list[str]) -> str | None:
    for line in block:
        words = line.split()
        if len(words) == 2 and words[0] == "host_layer":
            return words[1]
    return None


def apply(env: dict, say=print) -> dict:
    """The engine's environment with STRATA_QDH_ROW pointing at the rows that pass; no row passing takes it out (no donor)."""
    spec = env.get("STRATA_QDH_ROW")
    if not spec or not os.path.exists(spec + ".fit.json"):
        return env
    try:
        with open(spec + ".fit.json", encoding="utf-8") as f:
            fit = json.load(f)
        with open(spec, encoding="utf-8") as f:
            blocks = _blocks(f.read())
        cut = {side: float(env.get(name) or DEFAULT_CUTOFF) for side, name in CUTOFFS.items()}
        kept, left = [], []
        for block in blocks:
            layer = _host_layer(block)
            if layer is None:
                continue
            row = fit.get(layer)
            (kept if row is None or all(float(row[s]) >= cut[s] for s in cut) else left).append((layer, block))
        env = dict(env)
        if not kept:
            env.pop("STRATA_QDH_ROW")
        else:
            with open(spec + ".cut", "w", encoding="utf-8") as f:
                f.write("\nrow\n".join("\n".join(b) for _, b in kept) + "\n")
            env["STRATA_QDH_ROW"] = spec + ".cut"
        say(f"[strata] donor layers by map fit (forward >= {cut['fwd']:g}, return >= {cut['ret']:g}): "
            f"on {', '.join(x for x, _ in kept) or 'none'}; left out {', '.join(x for x, _ in left) or 'none'}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        say(f"[strata] donor layer fit cutoffs not applied ({spec}.fit.json): {e}")
    return env
