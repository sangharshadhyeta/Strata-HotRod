#!/usr/bin/env python3
"""QDH gate: the QFN config for a test arm, with every learned, pack and cache path moved into the gate's copies.

start_8095_qfn.sh runs `python3 -I $T/$QFN_CFG_SCRIPT` before it starts the engine.  startqfn (common.sh) points
QFN_CFG_SCRIPT here, and names the original config script in QFN_GATE_ORIG (make_qfn_cfg.py or make_qfn_full_cfg.py,
both in $T).  This script:
  1. runs the original script unchanged (it writes $T/qfn_cfg.json, as it always does);
  2. rewrites that file: every string under args, env, tokenizer, vision and prompt_cache_path that names a live root
     (QFN_GATE_MAP: a JSON list of [live_root, copy_root]) is moved to the copy (a path below a root keeps its tail);
     prompt_cache_path is set to QFN_GATE_CACHE, the gate's own cache folder;
  3. writes the rewritten file back to the same place.
Stdlib only.  Env: QFN_GATE_ORIG, QFN_GATE_MAP, QFN_GATE_CACHE (set by startqfn).
"""
import json
import os
import subprocess
import sys

T = "/root/.claude/jobs/743230e4/tmp"
CFG = os.path.join(T, "qfn_cfg.json")
MAPPED = ("args", "env", "tokenizer", "vision")


def remap(s, pairs):
    for live, copy in pairs:
        live = live.rstrip("/")
        if s == live or s.startswith(live + "/"):
            return copy.rstrip("/") + s[len(live):]
    return s


def remap_any(obj, pairs):
    if isinstance(obj, str):
        return remap(obj, pairs)
    if isinstance(obj, dict):
        return {k: remap_any(v, pairs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap_any(v, pairs) for v in obj]
    return obj


def main():
    orig = os.environ.get("QFN_GATE_ORIG", "")
    pairs = json.loads(os.environ.get("QFN_GATE_MAP", "[]"))
    cache = os.environ.get("QFN_GATE_CACHE", "")
    if not orig or not cache or not pairs:
        print("qfn_gate_cfg: QFN_GATE_ORIG, QFN_GATE_MAP and QFN_GATE_CACHE are required", file=sys.stderr)
        return 2
    subprocess.run([sys.executable, "-I", os.path.join(T, orig)], check=True)
    c = json.load(open(CFG, encoding="utf-8"))
    for key in MAPPED:
        if key in c:
            c[key] = remap_any(c[key], pairs)
    c["prompt_cache_path"] = cache
    with open(CFG, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=1)
    print("qfn_gate_cfg: %s rewritten: learned, pack and cache paths -> gate copies (cache %s)" % (CFG, cache))
    return 0


if __name__ == "__main__":
    sys.exit(main())
