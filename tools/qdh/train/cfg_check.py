#!/usr/bin/env python3
"""The live config check of an unbounded arm (the same rule as queue_hard5_unbounded.sh's unbounded_cfg_check):
answer_room false, reasoning_budget_tokens 0, --max-context 262144.  Exit 0 = OK, 1 = mismatch.
Usage: python3 -I cfg_check.py LAN_CFG_JSON MAX_TOKENS
"""
import json
import sys


def main(argv):
    c = json.load(open(argv[1]))
    a = c.get("args", [])
    ctx = a[a.index("--max-context") + 1] if "--max-context" in a else None
    ok = c.get("answer_room") is False and int(c.get("reasoning_budget_tokens") or 0) == 0 and ctx == "262144"
    print("answer_room:", c.get("answer_room"), " reasoning_budget_tokens:", c.get("reasoning_budget_tokens"),
          " max-context:", ctx, " reasoning_close_retry:", c.get("reasoning_close_retry"),
          " max_tokens cap:", argv[2], " ->", "OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
