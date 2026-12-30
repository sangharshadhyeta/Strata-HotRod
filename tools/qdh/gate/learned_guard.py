#!/usr/bin/env python3
"""QDH gate helper for the learned-state rule (15 Dec): no test engine may write a served model's live learned folder.

Stdlib only; run as `python3 -I learned_guard.py COMMAND ...` from common.sh.

Commands:
  variant35 SRC OUT LIVE_DIR COPY_DIR
      Writes the Q4_VARIANT file for a 35B test arm: SRC (the MTP serving variant, q4_variant_mtp.json) plus
      "remove" of the live --expert-profile / --expert-profile-save values and "add" of the same flags pointing into
      COPY_DIR.  make_qwen4_cfg.py applies it as: args = [a for a in args if a not in remove] + add.
  check CFG NAME [--forbid PATH ...] [--cache-ok PATH]
      Reads a generated engine config (qwen4_cfg.json / qfn_cfg.json) and exits 1 when any value of its args, env,
      tokenizer or other string fields names a forbidden path (equal to it or below it).  prompt_cache_path is
      checked the same way, except that --cache-ok names the one cache path that is allowed (the 35B's prompt cache is
      fixed in make_qwen4_cfg.py: it is backed up and restored by the gate instead).
  diff A B
      Compares two sha256 listings (lines "<hash>  <path>", or "MISSING <path>").  Prints "UNCHANGED" when they match,
      else one line per changed path: "changed <path>", "added <path>", "removed <path>".  Exit 0 both ways.
"""
import json
import os
import sys


def below(path, root):
    """True when path is root or lies under root (plain string test on normalised paths)."""
    root = root.rstrip("/")
    return path == root or path.startswith(root + "/")


def strings(obj, key=None):
    """Every string value in a JSON object, with its key (dict keys are not values and are skipped)."""
    if isinstance(obj, str):
        yield key, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v, key)


def variant35(src, out, live, copy):
    v = json.load(open(src, encoding="utf-8"))
    live = live.rstrip("/")
    copy = copy.rstrip("/")
    lp_empty = os.path.join(live, "profile-empty.bin")
    lp_save = os.path.join(live, "profile-learned.bin")
    v["remove"] = list(v.get("remove", [])) + ["--expert-profile", "--expert-profile-save", lp_empty, lp_save]
    v["add"] = list(v.get("add", [])) + ["--expert-profile", os.path.join(copy, "profile-empty.bin"),
                                         "--expert-profile-save", os.path.join(copy, "profile-learned.bin")]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(v, f, indent=1)
    print("variant written: %s (profile and save paths -> %s)" % (out, copy))


def check(cfg, name, forbid, cache_ok):
    c = json.load(open(cfg, encoding="utf-8"))
    bad = []
    for key, s in strings(c.get("args", []), "args"):
        bad += [(key, s, r) for r in forbid if below(s, r) or (r + "/") in s]
    for key, s in strings(c.get("env", {}), "env"):
        bad += [("env." + str(key), s, r) for r in forbid if below(s, r) or (r + "/") in s]
    for key in ("tokenizer", "cwd", "exe", "model_name"):
        v = c.get(key)
        if isinstance(v, str):
            bad += [(key, v, r) for r in forbid if below(v, r) or (r + "/") in v]
    pc = c.get("prompt_cache_path")
    if pc is not None and cache_ok is not None and os.path.normpath(pc) != os.path.normpath(cache_ok):
        bad += [("prompt_cache_path", pc, r) for r in forbid if below(pc, r)]
    if pc is not None and cache_ok is None:
        bad += [("prompt_cache_path", pc, r) for r in forbid if below(pc, r)]
    if bad:
        print("REFUSED %s: %d value(s) name a live path:" % (name, len(bad)))
        for key, s, r in bad[:20]:
            print("  %s = %s  (live: %s)" % (key, s[:200], r))
        return 1
    print("config check ok (%s): prompt_cache_path = %s" % (name, pc))
    return 0


def read_listing(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("MISSING "):
                out[line[len("MISSING "):]] = "MISSING"
            else:
                h, _, p = line.partition("  ")
                out[p] = h
    return out


def diff(a, b):
    A = read_listing(a)
    B = read_listing(b)
    lines = []
    for p in sorted(set(A) | set(B)):
        if p not in A:
            lines.append("added %s" % p)
        elif p not in B:
            lines.append("removed %s" % p)
        elif A[p] != B[p]:
            lines.append("changed %s" % p)
    print("\n".join(lines) if lines else "UNCHANGED")
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "variant35" and len(rest) == 4:
        variant35(*rest)
        return 0
    if cmd == "check" and len(rest) >= 2:
        cfg, name = rest[0], rest[1]
        forbid, cache_ok, i = [], None, 2
        while i < len(rest):
            if rest[i] == "--forbid":
                forbid.append(rest[i + 1])
                i += 2
            elif rest[i] == "--cache-ok":
                cache_ok = rest[i + 1]
                i += 2
            else:
                print("unknown argument %s" % rest[i])
                return 2
        return check(cfg, name, forbid, cache_ok)
    if cmd == "diff" and len(rest) == 2:
        return diff(rest[0], rest[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
