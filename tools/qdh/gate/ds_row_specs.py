#!/usr/bin/env python3
"""ds_row_specs.py - the QDH donor row specs for the heterogeneous host/donor pair (35B host, DeepSeek-V4.1-Flash-1214 donor).

The maps come from align.py run on the two RTR2 recordings of baby step 16/17 (the host's and the donor's router traces on
the same replay conversations): align --a host_trace.rtr2 --b ds_trace.rtr2 --out DIR writes DIR/maps/a00_b00_*.npy for
the best pair (host layer a, donor layer b; expect 35B L00 <-> DS L00, widths 2048 -> 5120).

Specs written (ROW = the --out dir, beside maps/):
  spec_fixed_w1.spec   fixed mode: one DS donor expert (37), weight 1 - the row_ref.py check's spec (STRATA_QDH_ROW_DUMP)
  spec_router_w005.spec router mode: donor_top_n 6 (DS's own top-k), donor_resident 8 of the ds1214 profile, renorm 1,
                       weight 0.05 - the D2 run's spec (the row's weight must be > 0: the row kernel skips g == 0)
  spec_router_w1.spec  the same router row at weight 1

Usage:  ds_row_specs.py ALIGN_DIR [--row DIR]     (ALIGN_DIR holds maps/ and report.json; default --row ALIGN_DIR)
Shapes are asserted before a spec is written (fwd_W [2048, 5120], the means, bwd_W [5120, 2048]).
"""
import argparse
import os

import numpy as np

H_HOST = 2048        # the 35B host's n_embd
Q_DONOR = 5120       # DeepSeek-V4.1-Flash-1214's n_embd
DONOR_PACK = "/mnt/nvme/strata-data/packs/ds1214"
DONOR_GGUF = "/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K"
DONOR_PROFILE = DONOR_PACK + "/expert-profile.bin"
EXPERT = 37


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("align_dir")
    ap.add_argument("--row", default=None)
    ap.add_argument("--top-n", type=int, default=6)
    ap.add_argument("--resident", type=int, default=8)
    ap.add_argument("--donor-profile", default=DONOR_PROFILE,
                    help="the resident experts' profile (baby step 22: the dense replay's pick counts, in the pack's "
                         "raw uint32[n_layers][n_expert] format; read_donor_profile ranks it per layer)")
    args = ap.parse_args()
    profile = args.donor_profile
    if not os.path.exists(profile):
        raise SystemExit("ds_row_specs: no such profile: %s" % profile)
    row = args.row or args.align_dir
    maps_dir = os.path.join(args.align_dir, "maps")
    m = lambda name: os.path.join(maps_dir, "a00_b00_%s.npy" % name)
    # the best pair's tag: a00_b00 unless the report says otherwise
    import json
    rep = json.load(open(os.path.join(args.align_dir, "report.json")))
    p0 = rep["pairs"][0]
    tag = "a%02d_b%02d" % (p0["a_layer"], p0["b_layer"])
    m = lambda name: os.path.join(maps_dir, "%s_%s.npy" % (tag, name))
    want = {"fwd_W": (H_HOST, Q_DONOR), "fwd_in_mean": (H_HOST,), "fwd_out_mean": (Q_DONOR,),
            "bwd_W": (Q_DONOR, H_HOST), "bwd_in_mean": (Q_DONOR,), "bwd_out_mean": (H_HOST,)}
    paths = {}
    for k, shape in want.items():
        a = np.load(m(k), mmap_mode="r")
        if tuple(a.shape) != shape or a.dtype != np.float32:
            raise SystemExit("%s: %s is %s %s, want %s float32" % (tag, k, a.shape, a.dtype, shape))
        paths[k] = m(k)
    print("%s: %s <-> DS L%02d, maps %s ok" % (tag, "host L%02d" % p0["a_layer"], p0["b_layer"], maps_dir))

    def spec(title, weight, router):
        lines = ["# %s" % title, "# written by tools/qdh/gate/ds_row_specs.py (baby step 16/17)",
                 "host_layer %d" % p0["a_layer"], "donor_layer %d" % p0["b_layer"]]
        if router:
            lines += ["donor_top_n %d" % args.top_n, "donor_resident %d" % args.resident,
                      "donor_profile %s" % profile, "donor_renorm 1"]
        else:
            lines += ["donor_expert %d" % EXPERT]
        lines += ["weight %s" % weight, "donor_pack %s" % DONOR_PACK, "donor_shard_dir %s" % DONOR_GGUF]
        for k in ("fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean"):
            lines.append("%s %s" % (k, paths[k]))
        return "\n".join(lines) + "\n"

    os.makedirs(row, exist_ok=True)
    for name, text in (("spec_fixed_w1.spec", spec("(fixed) DS donor expert %d, weight 1 - the row_ref check's spec" % EXPERT, 1, False)),
                       ("spec_router_w005.spec", spec("(router) DS top %d of resident %d, renorm 1, weight 0.05 - the D2 run's spec" % (args.top_n, args.resident), 0.05, True)),
                       ("spec_router_w1.spec", spec("(router) as above at weight 1", 1, True))):
        with open(os.path.join(row, name), "w") as f:
            f.write(text)
        print("wrote %s" % os.path.join(row, name))


if __name__ == "__main__":
    main()