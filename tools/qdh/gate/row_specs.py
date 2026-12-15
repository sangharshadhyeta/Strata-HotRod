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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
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
