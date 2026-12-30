#!/usr/bin/env python3
"""QDH gate: writes the row spec files (the engine's STRATA_QDH_ROW format: tools/qdh/row_ref.py docstring and
docs/qdh-proposals/engine_m5_notes.md "Row v2") under /mnt/nvme/strata-data/qdh/row2/.

Roles (checked 14 Dec): align1/report.json has a = the 35B recording (H 2048) and b = the Qwen3.8 Flash-Next recording
(H 2560); the first pair is host layer 0 <-> donor layer 0.  The maps a00_b00_* therefore are:
    fwd_W  [H_host, Q_donor] = [2048, 2560] for the 35B host   (align's fwd map: a -> b)
    bwd_W  [Q_donor, H_host] = [2560, 2048]                   (align's bwd map: b -> a)
Exchanged roles (QFN host, 35B donor): the host->donor map must be [2560, 2048] = the bwd files, and the donor->host
map [2048, 2560] = the fwd files; the means swap the same way.  Every map shape is asserted below before a spec is written.

Specs written (ROW2 = /mnt/nvme/strata-data/qdh/row2):
  spec_a_fixed_w0.spec        fixed mode, host L0, donor L0, donor expert 37, weight 0 (QFN donor)
  spec_b_fixed_w1.spec        the same at weight 1
  spec_c_router_w1.spec       router mode: donor_top_n 4, donor_resident 32 of the QFN profile, donor_renorm 1, weight 1
  spec_d_router_w01.spec      the same as c at weight 0.1
  spec_e0_exch_router_w0.spec EXCHANGED: QFN host, 35B donor, router mode (top_n 4, resident 32 of the 35B profile,
                              renorm 1), weight 0
  spec_e1_exch_router_w1.spec the same at weight 1
  spec_f_fixed_w01.spec       fixed mode (expert 37) at weight 0.1, no router (the small-weight leg without the router)

donor_native (14 Dec): the GGUF shard a pack line without a shard column reads from, as a NAME beside donor_shard_dir
(row.cpp: read_pack_line, `native`; resolve(donor_shard_dir, name)).  The 35B pack (v3, 8 columns) has no shard column, so the
exchanged specs (e0, e1) need it.  The QFN pack (v4, 9 columns, every line named) never reads it: it is written on the QFN
specs too, where it is inert (checked by row_specs.py --dry-run: every QFN line has a non-empty shard column).

Usage:  row_specs.py [--dry-run]     --dry-run prints the specs and the shape checks, writes nothing.
Needs numpy (the venv): /home/Projects/hotrod/Strata/.venv/bin/python tools/qdh/gate/row_specs.py
"""
import argparse
import os
import sys

import numpy as np

MAPS = "/mnt/nvme/strata-data/qdh/align1/maps"
ROW2 = "/mnt/nvme/strata-data/qdh/row2"
HOST_PACK = "/mnt/nvme/qwen4-pack/ud-q4_k_xl"
DONOR_PACK = "/mnt/nvme/strata-data/packs/q4kxl"
HOST_GGUF = "/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL"
DONOR_GGUF = "/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL"
HOST_PROFILE = "/mnt/nvme/qwen4-pack/learned/profile-learned.bin"
DONOR_PROFILE = "/mnt/nvme/strata-data/test-profile/expert-profile.bin"
EXPERT = 37
# donor_native: the --native shard of each pack, by name (the headers of the two packs say which file the offsets are in)
HOST_NATIVE = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DONOR_NATIVE = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"


def m(name):
    return os.path.join(MAPS, "a00_b00_%s.npy" % name)


# the forward (a -> b) and backward (b -> a) files of the pair host L0 <-> donor L0
AB = {"fwd_W": m("fwd_W"), "fwd_in_mean": m("fwd_in_mean"), "fwd_out_mean": m("fwd_out_mean"),
      "bwd_W": m("bwd_W"), "bwd_in_mean": m("bwd_in_mean"), "bwd_out_mean": m("bwd_out_mean")}
# the same files for the exchanged roles: host QFN (b), donor 35B (a)
BA = {"fwd_W": AB["bwd_W"], "fwd_in_mean": AB["bwd_in_mean"], "fwd_out_mean": AB["bwd_out_mean"],
      "bwd_W": AB["fwd_W"], "bwd_in_mean": AB["fwd_in_mean"], "bwd_out_mean": AB["fwd_out_mean"]}


def check_maps(maps, H, Q, label):
    """fwd: [H,Q], fwd_in [H], fwd_out [Q]; bwd: [Q,H], bwd_in [Q], bwd_out [H] (float32). Returns the shapes."""
    want = {"fwd_W": (H, Q), "fwd_in_mean": (H,), "fwd_out_mean": (Q,),
            "bwd_W": (Q, H), "bwd_in_mean": (Q,), "bwd_out_mean": (H,)}
    for k, shape in want.items():
        a = np.load(maps[k], mmap_mode="r")
        if tuple(a.shape) != shape or a.dtype != np.float32:
            raise SystemExit("%s: %s is %s %s, want %s float32" % (label, k, a.shape, a.dtype, shape))
    return "%s ok: H=%d Q=%d" % (label, H, Q)


def spec(title, host_layer, donor_layer, weight, maps, donor_pack, donor_gguf, router, profile=None,
         top_n=4, resident=32, renorm=1, native=None):
    lines = ["# %s" % title, "# written by tools/qdh/gate/row_specs.py (14 Dec)",
             "host_layer %d" % host_layer, "donor_layer %d" % donor_layer]
    if router:
        lines += ["donor_top_n %d" % top_n, "donor_resident %d" % resident, "donor_profile %s" % profile,
                  "donor_renorm %d" % renorm]
    else:
        lines += ["donor_expert %d" % EXPERT]
    lines += ["weight %s" % weight, "donor_pack %s" % donor_pack, "donor_shard_dir %s" % donor_gguf]
    if native:
        lines.append("donor_native %s" % native)
    for k in ("fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean"):
        lines.append("%s %s" % (k, maps[k]))
    return "\n".join(lines) + "\n"


def build():
    # the widths come from the forward map's header: fwd_W is [H_host, Q_donor]; check_maps then asserts every other map
    H_host_35b, Q_qfn = np.load(AB["fwd_W"], mmap_mode="r").shape
    out = []
    out.append(("spec_a_fixed_w0.spec", spec("(a) fixed, QFN donor expert 37, weight 0", 0, 0, 0, AB, DONOR_PACK,
                                             DONOR_GGUF, router=False, native=DONOR_NATIVE)))
    out.append(("spec_b_fixed_w1.spec", spec("(b) fixed, QFN donor expert 37, weight 1", 0, 0, 1, AB, DONOR_PACK,
                                             DONOR_GGUF, router=False, native=DONOR_NATIVE)))
    out.append(("spec_c_router_w1.spec", spec("(c) router top 4 of QFN resident 32, renorm 1, weight 1", 0, 0, 1, AB,
                                              DONOR_PACK, DONOR_GGUF, router=True, profile=DONOR_PROFILE,
                                              native=DONOR_NATIVE)))
    out.append(("spec_d_router_w01.spec", spec("(d) router as (c) at weight 0.1", 0, 0, 0.1, AB, DONOR_PACK,
                                               DONOR_GGUF, router=True, profile=DONOR_PROFILE, native=DONOR_NATIVE)))
    out.append(("spec_e0_exch_router_w0.spec", spec("(e) EXCHANGED: QFN host, 35B donor, router top 4 of 35B resident 32, weight 0",
                                                    0, 0, 0, BA, HOST_PACK, HOST_GGUF, router=True, profile=HOST_PROFILE,
                                                    native=HOST_NATIVE)))
    out.append(("spec_e1_exch_router_w1.spec", spec("(e) EXCHANGED: QFN host, 35B donor, router top 4 of 35B resident 32, weight 1",
                                                    0, 0, 1, BA, HOST_PACK, HOST_GGUF, router=True, profile=HOST_PROFILE,
                                                    native=HOST_NATIVE)))
    out.append(("spec_f_fixed_w01.spec", spec("(f) fixed, QFN donor expert 37, weight 0.1", 0, 0, 0.1, AB, DONOR_PACK,
                                              DONOR_GGUF, router=False, native=DONOR_NATIVE)))
    shapes = [check_maps(AB, H_host_35b, Q_qfn, "35B host (fwd a->b)"),
              check_maps(BA, Q_qfn, H_host_35b, "QFN host (exchanged)")]
    shapes.append(pack_check(DONOR_PACK, DONOR_NATIVE, "QFN pack: every line has a shard column"))
    shapes.append(pack_check(HOST_PACK, HOST_NATIVE, "35B pack: lines without a shard column (donor_native used)"))
    return out, shapes


def pack_check(pack, native, label):
    """The pack's layer lines: 'with shard column' and 'without' counts (a line without one reads donor_native)."""
    n_with = n_without = 0
    for line in open(os.path.join(pack, "native_experts.txt")):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        if len(f) == 9 and f[8]:
            n_with += 1
        elif len(f) == 8:
            n_without += 1
        else:
            raise SystemExit("%s: unexpected line: %s" % (label, line.rstrip()))
    return "%s: %d with a shard column, %d without (donor_native %s)" % (label, n_with, n_without, native)


# ---- v3: several rows, and the donor pool (`pick router`) ---------------------------------------------------------------------------------
# The engine's spec v3 (src/qdh/row.cpp load_spec_rows): a file with no `row` line is one v2 row; blocks separated by a line `row` are
# the rows of a v3 spec.  A pool row (`pick router`) takes topk, pool_ram_mib, min_prob and scale instead of the v2 router keys.

# the five host layers with a fitted map (align1/report.json, the best fit per host layer: fwd test_r2 .49, .35, .29, .25, .23).
# (host layer, donor layer, map tag).  The brief's a04_b04 / a14_b14 do not exist: host 4 is fitted to donor 5, host 14 to donor 22.
POOL_PAIRS = [(0, 0, "a00_b00"), (1, 1, "a01_b01"), (2, 2, "a02_b02"), (4, 5, "a04_b05"), (14, 22, "a14_b22")]
POOL_KEYS = ("topk", "pool_ram_mib", "min_prob", "scale")
V2_ROUTER_KEYS = ("donor_expert", "donor_top_n", "donor_renorm", "donor_experts", "donor_resident", "donor_profile")
# the demand gate (spec key `gate`, include/strata/qdh/demand_gate.hpp): its defaults and the reader that mirrors the engine's parse_gate
GATE_DEFAULTS = {"on": 2.5, "off": 1.5, "ema": 0.5, "dwell": 4, "warm": 8}
GATE_SIGNALS = ("entropy",)
GATE_INT_OPTS = ("dwell", "warm")
V3_KEYS = ("host_layer", "donor_layer", "weight", "donor_pack", "donor_shard_dir", "donor_native", "dump_rows",
           "fwd_W", "fwd_U", "fwd_V", "fwd_rank", "bwd_W", "bwd_U", "bwd_V", "bwd_rank", "fwd_in_mean", "fwd_out_mean",
           "bwd_in_mean", "bwd_out_mean", "donor_n_embd", "donor_n_ff", "donor_n_expert", "pick", "topk", "pool_ram_mib",
           "min_prob", "scale", "donor_expert", "donor_top_n", "donor_renorm", "donor_experts", "donor_resident",
           "donor_profile", "gate")
REQUIRED = ("host_layer", "donor_layer", "weight", "donor_pack", "fwd_in_mean", "fwd_out_mean", "bwd_in_mean", "bwd_out_mean")


def gate_value(signal="entropy", **opts):
    """The value of a `gate` key: the signal, then all five options in the engine's order (defaults from GATE_DEFAULTS).  Refuses what
    the engine refuses: an unknown signal or option, ema outside (0, 1], dwell or warm below 0, off not below on."""
    if signal not in GATE_SIGNALS:
        raise ValueError("gate takes the signal entropy: %r" % (signal,))
    g = dict(GATE_DEFAULTS)
    for k, v in opts.items():
        if k not in GATE_DEFAULTS:
            raise ValueError("unknown gate option %r" % (k,))
        if v is not None:
            g[k] = v
    if not 0.0 < float(g["ema"]) <= 1.0:
        raise ValueError("gate ema must be in (0, 1]")
    if int(g["dwell"]) < 0 or int(g["warm"]) < 0:
        raise ValueError("gate dwell and warm are whole numbers >= 0")
    if not float(g["off"]) < float(g["on"]):
        raise ValueError("gate off must be below on (hysteresis); give both")
    parts = [signal]
    for k in ("on", "off", "ema", "dwell", "warm"):
        parts.append(k)
        parts.append(repr(float(g[k])) if k in ("on", "off", "ema") else str(int(g[k])))
    return " ".join(parts)


def parse_gate_value(value):
    """Reference reader of a `gate` value (the rules of row.cpp parse_gate): returns the parameter dict, or raises ValueError."""
    words = value.split()
    if not words or words[0] not in GATE_SIGNALS:
        raise ValueError("gate takes the signal 'entropy' (the router margin signal is not built in this tree): %r" % value)
    g = dict(GATE_DEFAULTS)
    seen = set()
    rest = words[1:]
    for i in range(0, len(rest), 2):
        k = rest[i]
        if i + 1 >= len(rest):
            raise ValueError("gate option %r has no value" % k)
        t = rest[i + 1]
        if k in seen:
            raise ValueError("gate option %r given twice" % k)
        seen.add(k)
        if k not in GATE_DEFAULTS:
            raise ValueError("unknown gate option %r (on, off, ema, dwell, warm)" % k)
        if "_" in t:   # strtod and strtoll (the engine) read no digit separators; Python's float and int would
            raise ValueError("gate option %r is not a number: %s" % (k, t))
        try:
            if k in GATE_INT_OPTS:
                g[k] = int(t)
            else:
                x = float(t)
                if x != x or x in (float("inf"), float("-inf")):
                    raise ValueError
                g[k] = x
        except ValueError:
            raise ValueError("gate option %r is not a number: %s" % (k, t))
    if not 0.0 < g["ema"] <= 1.0:
        raise ValueError("gate ema must be in (0, 1]")
    if g["dwell"] < 0 or g["warm"] < 0:
        raise ValueError("gate dwell and warm are whole numbers >= 0")
    if not g["off"] < g["on"]:
        raise ValueError("gate off must be below on (hysteresis); give both")
    return g


def pool_block(host_layer, donor_layer, maps, donor_pack, donor_gguf, native, weight, topk, pool_ram_mib, min_prob, scale, gate=None):
    """One pool row's lines (a block of a v3 spec, no `row` line in it).  scale True: the router's softmax weights; False: unit weights.
    gate: a gate value (gate_value) or None (always on)."""
    lines = ["host_layer %d" % host_layer, "donor_layer %d" % donor_layer, "pick router", "topk %d" % topk,
             "pool_ram_mib %d" % pool_ram_mib]
    if min_prob:
        lines.append("min_prob %s" % min_prob)
    if scale:
        lines.append("scale router")
    if gate is not None:
        lines.append("gate %s" % gate)
    lines += ["weight %s" % weight, "donor_pack %s" % donor_pack, "donor_shard_dir %s" % donor_gguf]
    if native:
        lines.append("donor_native %s" % native)
    for k in ("fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean"):
        lines.append("%s %s" % (k, maps[k]))
    return lines


def pool_maps(tag):
    """The six map files of one fitted pair (forward and backward), by their names in align1/maps (no file is opened)."""
    def f(name):
        return os.path.join(MAPS, "%s_%s.npy" % (tag, name))
    return {k: f(k) for k in ("fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean")}


def pool_spec_v3(title, weight=0.1, topk=1, pool_ram_mib=512, min_prob=0.0, scale=False, pairs=None, donor_pack=DONOR_PACK,
                 donor_gguf=DONOR_GGUF, native=DONOR_NATIVE, gate=None):
    """A v3 spec text: one `pick router` row per (host layer, donor layer, map tag) in `pairs` (default: the five fitted pairs), the rows
    separated by a line `row`.  Returns the text (nothing is written, no map is read)."""
    pairs = POOL_PAIRS if pairs is None else pairs
    out = ["# %s" % title, "# written by tools/qdh/gate/row_specs.py: spec v3, donor pool (pick router)"]
    for i, (h, d, tag) in enumerate(pairs):
        if i > 0:
            out.append("row")
        out += pool_block(h, d, pool_maps(tag), donor_pack, donor_gguf, native, weight, topk, pool_ram_mib, min_prob, scale, gate)
    return "\n".join(out) + "\n"


def parse_spec_v3(text):
    """Reference reader for the spec text (the rules of src/qdh/row.cpp load_spec_rows, not the engine itself): returns a list of
    rows, each a dict of its keys (values as strings), with the pool rule checked.  Raises ValueError with the reason."""
    blocks = [{}]
    for raw in text.splitlines():
        t = raw.strip()
        if not t or t.startswith("#"):
            continue
        if t == "row":
            blocks.append({})
            continue
        parts = t.split(None, 1)
        key = parts[0]
        value = parts[1].strip() if len(parts) > 1 else ""
        if key not in REQUIRED and key not in V3_KEYS:
            raise ValueError("unknown spec key '%s'" % key)
        if key in blocks[-1]:
            raise ValueError("spec key '%s' given twice" % key)
        if not value:
            raise ValueError("spec key '%s' has no value" % key)
        blocks[-1][key] = value
    rows = []
    for kv in blocks:
        for k in REQUIRED:
            if k not in kv:
                raise ValueError("spec has no '%s'" % k)
        pick = kv.get("pick")
        if pick is not None and pick not in ("fixed", "router"):
            raise ValueError("pick is fixed or router: %s" % pick)
        pool = pick == "router"
        if pool:
            for k in V2_ROUTER_KEYS:
                if k in kv:
                    raise ValueError("pick router takes topk and scale, not the v2 key '%s'" % k)
            topk = int(kv.get("topk", "1"))
            if topk < 1:
                raise ValueError("topk must be at least 1")
            pm = int(kv.get("pool_ram_mib", "512"))
            if pm < 1:
                raise ValueError("pool_ram_mib must be at least 1")
            mp = float(kv.get("min_prob", "0"))
            if not 0.0 <= mp <= 1.0:
                raise ValueError("min_prob must be a number in [0, 1]")
            if "scale" in kv and kv["scale"] != "router":
                raise ValueError("scale takes the word router")
        else:
            for k in POOL_KEYS:
                if k in kv:
                    raise ValueError("'%s' is a pool key; give pick router" % k)
        w = float(kv["weight"])
        if not 0.0 <= w <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        if "gate" in kv:
            parse_gate_value(kv["gate"])
        rows.append(dict(kv))
    hosts = [int(r["host_layer"]) for r in rows]
    for i in range(len(hosts)):
        for j in range(i):
            if hosts[i] == hosts[j]:
                raise ValueError("two rows on host layer %d" % hosts[i])
    return rows


def dump_rows_v3(rows):
    """The canonical text of parsed rows (the inverse of parse_spec_v3 for the rows it returns): keys in their given order."""
    blocks = []
    for r in rows:
        blocks.append("\n".join("%s %s" % (k, v) for k, v in r.items()))
    return "\nrow\n".join(blocks) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pool-v3", metavar="PATH", help="write the v3 donor-pool spec (the five fitted pairs, pick router) to PATH and exit")
    ap.add_argument("--weight", default="0.1")
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--pool-ram-mib", type=int, default=512, help="the RAM tier's budget (MiB) of the pool rows")
    ap.add_argument("--min-prob", type=float, default=0.0)
    ap.add_argument("--scale", action="store_true", help="softmax weights (scale router) instead of unit weights")
    ap.add_argument("--gate-entropy-on", type=float, metavar="T", help="pool rows: the demand gate on the entropy (nats); enters ON above T")
    ap.add_argument("--gate-entropy-off", type=float, metavar="T", help="with --gate-entropy-on: leaves ON below T (default 1.5)")
    ap.add_argument("--gate-ema", type=float, help="with --gate-entropy-on: EMA weight of the newest sample (default 0.5)")
    ap.add_argument("--gate-dwell", type=int, help="with --gate-entropy-on: windows a state holds (default 4)")
    ap.add_argument("--gate-warm", type=int, help="with --gate-entropy-on: windows held off at the start (default 8)")
    a = ap.parse_args()
    gate = None
    gate_flags = {"on": a.gate_entropy_on, "off": a.gate_entropy_off, "ema": a.gate_ema, "dwell": a.gate_dwell, "warm": a.gate_warm}
    if any(v is not None for v in gate_flags.values()):
        if a.gate_entropy_on is None:
            ap.error("the gate options need --gate-entropy-on T")
        try:
            gate = gate_value("entropy", **gate_flags)
        except ValueError as e:
            ap.error(str(e))
    if a.pool_v3:
        text = pool_spec_v3("donor pool: five fitted pairs", weight=a.weight, topk=a.topk, pool_ram_mib=a.pool_ram_mib,
                            min_prob=a.min_prob, scale=a.scale, gate=gate)
        with open(a.pool_v3, "w") as f:
            f.write(text)
        print("wrote", a.pool_v3)
        return 0
    specs, shapes = build()
    for s in shapes:
        print(s)
    for name, text in specs:
        print("----- %s" % name)
        print(text, end="")
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    os.makedirs(ROW2, exist_ok=True)
    for name, text in specs:
        with open(os.path.join(ROW2, name), "w") as f:
            f.write(text)
        print("wrote", os.path.join(ROW2, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
