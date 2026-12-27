#!/usr/bin/env python3
"""ds_serve.py - QDH baby step 23: the engine driver of the DeepSeek value test (Gate 1) and the engage label.

Two harnesses, both on the host engine (build/strata), both with the SAME clean routing config (the production
switches that change the picks or the combine are off: the stand-ins, the learned mask, the loop adapter, the
resident swap, the online learner - as stage_a.py's GRAD run wants them):

  gen   the short-read harness (quant_quality.py's shape): one `strata --serve` process, every segment's tokens fed
        as raw ids ("GEN 1 id,id,..."), read through the decode windows, STRATA_LOGPOS writing one line per position
        (pos, target id, logprob...).  The teacher-forced finite difference: the same token stream fed with the donor
        row on and off.  Writes OUT/NAME.logpos + OUT/NAME.seg.json (the line ranges per segment).
  cfg   writes a chat-path config JSON (the server's shape, record_pair.py replay's harness) from a base config:
        the clean env plus the trace switches and, optionally, STRATA_QDH_ROW / STRATA_CAPTURE / STRATA_QDH_ROW_DUMP.

The clean env (CLEAN_DEL): STRATA_ROUTE_RESIDENT* and STRATA_ROUTE_WMAX (the resident swap), STRATA_MASK (the
learned mask), STRATA_STANDIN_LEARN / STRATA_STANDIN_BALANCE (the stand-ins), STRATA_SUBFIT_APPLY, STRATA_LA_LEARN /
STRATA_LA_EXACT_W (the online learner), STRATA_LOOP_OWN_* / STRATA_STEER_LOOP / STRATA_LOOP_TYPE (the loop adapter).
--adapt-every becomes 100000 (expert adaptation off: the runs must be comparable to each other), --prompt-cache 0.

Usage
  ds_serve.py gen --config host_cfg.json --segs segs.json --out DIR --name NAME [--row SPEC] [--trace T]
  ds_serve.py cfg --config host_cfg.json --out CFG.json [--row SPEC] [--trace T] [--capture DIR] [--dump F]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

CLEAN_DEL = ("STRATA_ROUTE_RESIDENT", "STRATA_ROUTE_RESIDENT_RANKS", "STRATA_ROUTE_RESIDENT_EDGE", "STRATA_ROUTE_WMAX",
             "STRATA_MASK", "STRATA_STANDIN_LEARN", "STRATA_STANDIN_BALANCE", "STRATA_SUBFIT_APPLY", "STRATA_LA_LEARN",
             "STRATA_LA_EXACT_W", "STRATA_LOOP_OWN_GATE", "STRATA_LOOP_OWN_MIXER", "STRATA_LOOP_OWN_ENTRY",
             "STRATA_STEER_LOOP", "STRATA_LOOP_TYPE")
# the args the short-read harness replaces (quant_quality.py's FIXED shape)
DROP_VALUE = ("--expert-cache", "--adapt-every", "--pcie-frac", "--suffix-draft", "--prompt-cache", "--max-context",
              "--prefill", "--prompt-cache-every", "--short-read", "--conversation-cache-mib", "--eos-ids", "--kv",
              "--kv-resident", "--resident-budget-gib")
DROP_FLAG = ("--serve", "--vision", "--resident-experts", "--resident-cpu-experts")


def clean_env(env: dict) -> dict:
    return {k: v for k, v in env.items() if k not in CLEAN_DEL}


def host_args(args: list) -> list:
    """The config's args with the yardstick's replacements: adaptation off, no prompt cache, the short-read chunking."""
    out, i = [], 0
    while i < len(args):
        x = args[i]
        if x in DROP_FLAG:
            i += 1
            continue
        if x in DROP_VALUE:
            i += 2
            continue
        out.append(x)
        i += 1
    return out


def cmd_gen(a) -> int:
    cfg = json.load(open(a.config))
    segs = json.load(open(a.segs))
    env = clean_env(cfg.get("env", {}))
    env.update(a.env or [])
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    logpos = os.path.join(out, a.name + ".logpos")
    env["STRATA_LOGPOS"] = logpos
    if a.row:
        env["STRATA_QDH_ROW"] = os.path.abspath(a.row)
    if a.trace:
        env["STRATA_ROUTER_TRACE"] = os.path.abspath(a.trace)
        env["STRATA_ROUTER_TRACE_PREFILL"] = "1"
        env["STRATA_ROUTER_TRACE_PREFILL_EVERY"] = "1"
    maxlen = max(len(s["ids"]) for s in segs)
    args = [cfg["exe"], "--serve"] + host_args(cfg["args"]) + ["--adapt-every", "100000", "--prompt-cache", "0",
            "--prefill", "512", "--short-read", str(maxlen + 64), "--max-context", str(maxlen + 512)]
    if os.path.exists(logpos):
        os.unlink(logpos)
    errf = open(logpos + ".stderr.txt", "w")
    print("engine:", " ".join(args), flush=True)
    t0 = time.time()
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True,
                         cwd=cfg.get("cwd"), env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        p.kill()
        raise SystemExit("the engine ended before READY; see " + logpos + ".stderr.txt")
    print("ready in %.0fs" % (time.time() - t0), flush=True)
    ranges = []
    for s in segs:
        n0 = sum(1 for _ in open(logpos)) if os.path.exists(logpos) else 0
        p.stdin.write("GEN 1 " + ",".join(str(int(t)) for t in s["ids"]) + "\n")
        p.stdin.flush()
        done = None
        for line in p.stdout:
            if line.startswith(("DONE", "ERR")):
                done = line.strip()
                break
        if done is None or not done.startswith("DONE") or "nonfinite" in done:
            p.kill()
            raise SystemExit("%s: the engine answered %r; see %s" % (s["name"], done, logpos + ".stderr.txt"))
        n1 = sum(1 for _ in open(logpos))
        ranges.append({"name": s["name"], "first_line": n0, "end_line": n1, "n_ids": len(s["ids"])})
        print("%s: %d positions (%.0fs)" % (s["name"], n1 - n0, time.time() - t0), flush=True)
        if n1 - n0 < len(s["ids"]) // 2:
            p.kill()
            raise SystemExit("%s: only %d positions scored of %d tokens (the prompt took the batched path?)"
                             % (s["name"], n1 - n0, len(s["ids"])))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.kill()
    errf.close()
    with open(os.path.join(out, a.name + ".seg.json"), "w") as f:
        json.dump({"segments": ranges, "row": a.row, "config": a.config}, f, indent=1)
    print("wrote %s.logpos (%d segments) and %s.seg.json" % (os.path.join(out, a.name), len(ranges), os.path.join(out, a.name)),
          flush=True)
    return 0


def cmd_cfg(a) -> int:
    cfg = json.load(open(a.config))
    env = clean_env(cfg.get("env", {}))
    env.update(a.env or [])
    # the runs must be comparable to each other: expert adaptation off (the base config's --adapt-every 1 would let
    # every request swap the host's resident experts), no prompt cache
    args, i = cfg.get("args", []), 0
    out = []
    while i < len(args):
        if args[i] == "--adapt-every":
            out += ["--adapt-every", "100000"]
            i += 2
            continue
        out.append(args[i])
        i += 1
    cfg["args"] = out
    if a.row:
        env["STRATA_QDH_ROW"] = os.path.abspath(a.row)
    if a.trace:
        env["STRATA_ROUTER_TRACE"] = os.path.abspath(a.trace)
        env["STRATA_ROUTER_TRACE_PREFILL"] = "1"
        env["STRATA_ROUTER_TRACE_PREFILL_EVERY"] = "1"
        env["STRATA_ROUTER_TRACE_GRAD"] = "1"
    if a.capture:
        env["STRATA_CAPTURE"] = "1"
        env["STRATA_CAPTURE_DIR"] = os.path.abspath(a.capture)
        env["STRATA_CAPTURE_EVERY"] = "1"
        env["STRATA_CAPTURE_MODEL"] = "qdh-hetero-d23"
    if a.dump:
        env["STRATA_QDH_ROW_DUMP"] = os.path.abspath(a.dump)
    cfg["env"] = env
    cfg["log"] = a.trace + ".server.log" if a.trace else cfg.get("log")
    with open(a.out, "w") as f:
        json.dump(cfg, f, indent=1)
    print("wrote %s (row %s, trace %s)" % (a.out, a.row, a.trace), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--config", required=True)
    g.add_argument("--segs", required=True, help='JSON: [{"name": ..., "ids": [int]}]')
    g.add_argument("--out", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--row", default=None)
    g.add_argument("--trace", default=None)
    g.add_argument("--env", action="append", default=[])
    g.set_defaults(fn=cmd_gen)
    c = sub.add_parser("cfg")
    c.add_argument("--config", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--row", default=None)
    c.add_argument("--trace", default=None)
    c.add_argument("--capture", default=None)
    c.add_argument("--dump", default=None)
    c.add_argument("--env", action="append", default=[])
    c.set_defaults(fn=cmd_cfg)
    args = ap.parse_args()
    env = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v
    args.env = env
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())