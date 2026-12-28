#!/usr/bin/env python3
"""Baby step 27: the donor row's spec for the extra loop pass, written from a DONOR DESCRIPTION.

The donor is described by its alignment directory (the align tooling's output: report.json with the layer partners and the
maps/ directory with one map per layer each way), its pack and its router profile.  Nothing about DeepSeek is written in
here: the layers, the partners, the map files and the expert counts all come from the description.

One v3 spec row per looping host layer:

    host_layer  L            the host layer the row hooks (the loop pass revisits it)
    donor_layer P            the donor layer that partners L (the description's pairs)
    donor_top_n K            the donor router's picks per token
    donor_resident M         the first M experts of the layer in the profile are the candidate set
    donor_profile PATH       the donor pack's expert-profile.bin (STRP rank order)
    donor_renorm 1           the picks' weights renormalised (the engine's router rule)
    weight W                 the fixed share g: bo += g * (y - routed)
    loop_pass 1              the row runs only on the extra passes (pass > 0) of a looping window
    replace 1                the row REPLACES the host's routed experts at the share g (weight 1 overwrites them)
    + the pack, the shard dir and the six map files (a<L>_b<P>_*)

Usage:
  loop_row_specs.py --align /mnt/nvme/qdh_hetero/align_loop --donor-pack /mnt/nvme/strata-data/packs/ds1214 \
                    --donor-shard-dir /mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K \
                    --weight 0.05 --top-n 6 --resident 8 --out /path/spec_loop_w005.spec
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--align", required=True, help="the donor description's alignment directory (report.json + maps/)")
    ap.add_argument("--donor-pack", required=True, help="the donor's pack directory (native_experts.txt, expert-profile.bin)")
    ap.add_argument("--donor-shard-dir", default="", help="the donor's GGUF shard directory (default: the pack directory)")
    ap.add_argument("--donor-profile", default="", help="the donor's expert profile (default: <donor-pack>/expert-profile.bin)")
    ap.add_argument("--weight", type=float, required=True, help="the fixed share g, in [0, 1]")
    ap.add_argument("--top-n", type=int, default=6, help="the donor router's picks per token")
    ap.add_argument("--resident", type=int, default=8, help="the candidate set: the first M experts of the layer in the profile")
    ap.add_argument("--no-replace", action="store_true", help="rows add beside the host's routed experts (the default replaces)")
    ap.add_argument("--no-loop-pass", action="store_true",
                    help="rows run on every pass, pass 0 included (baby step 27's arm D: rows on all tokens)")
    ap.add_argument("--supp-dir", default="",
                    help="the supported map's directory (L<L>_M<P>_supp_k0_W.npy and the PCA basis L<L>_M<P>_pca_{mu,V}.npy): "
                         "the row's donor input is the host's state AND the donor's own state at the token")
    ap.add_argument("--donor-state-dir", default="",
                    help="the donor engine's state dump (state_L<L>.bin + donor_idx.bin), for --supp-dir")
    ap.add_argument("--return-map", default="",
                    help="expert_probe.py return-map's output directory (ret/a<L>_b<P>_n<K>/bwd_*.npy): the bwd map "
                         "fitted to the EXPERT OUTPUT (the host's routed output vs the donor's top-n mixture), which is "
                         "what the row's bwd actually maps (the align report's bwd map targets residual->residual)")
    ap.add_argument("--out", required=True, help="the spec file to write")
    a = ap.parse_args()

    rep = json.load(open(os.path.join(a.align, "report.json")))
    pairs = rep["pairs"]
    if not pairs:
        print("the alignment directory has no layer pairs", file=sys.stderr)
        return 1
    maps = os.path.join(a.align, "maps")
    if not os.path.isdir(maps):
        print("no maps directory in %s" % a.align, file=sys.stderr)
        return 1
    profile = a.donor_profile or os.path.join(a.donor_pack, "expert-profile.bin")
    if not os.path.exists(profile):
        print("no donor profile at %s" % profile, file=sys.stderr)
        return 1
    shard_dir = a.donor_shard_dir or a.donor_pack

    blocks = []
    for p in sorted(pairs, key=lambda q: q["a_layer"]):
        L, P = p["a_layer"], p["b_layer"]
        fwd_W = os.path.join(maps, "a%d_b%d_fwd_W.npy" % (L, P))
        bwd_W = os.path.join(maps, "a%d_b%d_bwd_W.npy" % (L, P))
        for f in (fwd_W, bwd_W,
                  os.path.join(maps, "a%d_b%d_fwd_in_mean.npy" % (L, P)),
                  os.path.join(maps, "a%d_b%d_fwd_out_mean.npy" % (L, P)),
                  os.path.join(maps, "a%d_b%d_bwd_in_mean.npy" % (L, P)),
                  os.path.join(maps, "a%d_b%d_bwd_out_mean.npy" % (L, P))):
            if not os.path.exists(f):
                print("missing map file %s" % f, file=sys.stderr)
                return 1
        bwd_W = os.path.join(maps, "a%d_b%d_bwd_W.npy" % (L, P))
        bwd_in = os.path.join(maps, "a%d_b%d_bwd_in_mean.npy" % (L, P))
        bwd_out = os.path.join(maps, "a%d_b%d_bwd_out_mean.npy" % (L, P))
        if a.return_map:
            rd = os.path.join(a.return_map, "ret", "a%02d_b%02d_n%d" % (L, P, a.top_n))
            for f in (os.path.join(rd, "bwd_W.npy"), os.path.join(rd, "bwd_in_mean.npy"), os.path.join(rd, "bwd_out_mean.npy")):
                if not os.path.exists(f):
                    print("missing return-map file %s" % f, file=sys.stderr)
                    return 1
            bwd_W, bwd_in, bwd_out = os.path.join(rd, "bwd_W.npy"), os.path.join(rd, "bwd_in_mean.npy"), os.path.join(rd, "bwd_out_mean.npy")
        supp = ""
        if a.supp_dir:
            sw = os.path.join(a.supp_dir, "L%02d_M%02d_supp_k0_W.npy" % (L, P))
            for f in (sw, os.path.join(a.supp_dir, "L%02d_M%02d_supp_k0_in_mean.npy" % (L, P)),
                      os.path.join(a.supp_dir, "L%02d_M%02d_supp_k0_out_mean.npy" % (L, P)),
                      os.path.join(a.supp_dir, "L%02d_M%02d_pca_mu.npy" % (L, P)),
                      os.path.join(a.supp_dir, "L%02d_M%02d_pca_V.npy" % (L, P))):
                if not os.path.exists(f):
                    print("missing supported-map file %s" % f, file=sys.stderr)
                    return 1
            if not a.donor_state_dir or not os.path.isdir(a.donor_state_dir):
                print("--supp-dir needs --donor-state-dir (a directory with state_L*.bin and donor_idx.bin)", file=sys.stderr)
                return 1
            supp = """
supp_W {sw}
supp_in_mean {si}
supp_out_mean {so}
supp_pca_mu {smu}
supp_pca_V {sv}
donor_state_dir {dsd}""".format(sw=sw, si=os.path.join(a.supp_dir, "L%02d_M%02d_supp_k0_in_mean.npy" % (L, P)),
                                 so=os.path.join(a.supp_dir, "L%02d_M%02d_supp_k0_out_mean.npy" % (L, P)),
                                 smu=os.path.join(a.supp_dir, "L%02d_M%02d_pca_mu.npy" % (L, P)),
                                 sv=os.path.join(a.supp_dir, "L%02d_M%02d_pca_V.npy" % (L, P)), dsd=a.donor_state_dir)
        blocks.append("""host_layer {L}
donor_layer {P}
donor_top_n {K}
donor_resident {M}
donor_profile {profile}
donor_renorm 1
weight {w}
loop_pass {lp}
replace {rep}
donor_pack {pack}
donor_shard_dir {shard}
fwd_W {maps}/a{L}_b{P}_fwd_W.npy
fwd_in_mean {maps}/a{L}_b{P}_fwd_in_mean.npy
fwd_out_mean {maps}/a{L}_b{P}_fwd_out_mean.npy
bwd_W {bwd_w}
bwd_in_mean {bwd_i}
bwd_out_mean {bwd_o}{supp}""".format(L=L, P=P, K=a.top_n, M=a.resident, profile=profile, w=a.weight,
                                                         rep=0 if a.no_replace else 1, pack=a.donor_pack, shard=shard_dir, maps=maps,
                                                         lp=0 if a.no_loop_pass else 1, supp=supp,
                                                         bwd_w=bwd_W, bwd_i=bwd_in, bwd_o=bwd_out))

    for i, b in enumerate(blocks):
        blocks[i] = ("row\n" if i else "") + b
    head = ("# baby step 27: the donor row in the extra loop pass, fixed share %.3f, %s.\n"
            "# Written from the donor description %s (partners and maps), not from written-in values.\n"
            % (a.weight, "REPLACE" if not a.no_replace else "add-beside", a.align))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(head + "\n".join(blocks) + "\n")
    print("wrote %s: %d rows (host layers %s), weight %.3f, %s"
          % (a.out, len(blocks), ",".join(str(p["a_layer"]) for p in sorted(pairs, key=lambda q: q["a_layer"])), a.weight,
             "replace" if not a.no_replace else "add beside"))
    return 0


if __name__ == "__main__":
    sys.exit(main())