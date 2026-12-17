#!/usr/bin/env python3
"""Layer 0 donor selection, the preparation steps (no engine, no GPU).

Subcommands
  discover  --rec QFN.rtr2 --H 2560 --layer 0 --top 8 --random 8 --seed S --experts 512 --out DIR
            Counts the donor's OWN router picks at donor layer 0 on the recorded discovery text (the QFN recording
            rec/qfn_prompts.rtr2: the chat prompts the maps were fitted on; not the scoring text).  Chooses the top-N
            experts by count (ties: the lower id), and N seeded random experts from the rest.  Writes DIR/choices.json
            and DIR/discovery_counts.tsv.  Nothing about the scoring text is read.
  specs     --out DIR --experts 12,40,... [--permuted E]
            Writes one fixed-row spec per expert (DIR/specs/fixed_e<E>.spec: spec f with donor_expert E, weight 0.1) and,
            with --permuted E, the permuted-map control (DIR/specs/perm_e<E>.spec: spec g with donor_expert E).  The
            maps are the existing align1 files (read only); the shapes are checked before anything is written.
  cfg       --out DIR
            Writes DIR/cfg.json: the scorer config of the Unsloth 35B that gate_check2 used (cfg_unsloth_gate.json), with
            its --expert-profile and --expert-profile-save paths moved into DIR (the live learned folder is only read,
            once, copied into DIR; nothing writes there).
  pick      --out DIR --ref ARM_A0 --arms ARM1,ARM2,...
            Selection part (segments code + docs) only: the arm with the lowest mean NLL change against the no-row arm.
            Writes DIR/best.json.

The scorer's segment names and the split are fixed here: SELECT = code, docs; HELDOUT = english, multilingual, agent.
"""
import argparse
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/Projects/hotrod/Strata-donor-gate"
Q4 = "/home/Projects/hotrod/Strata-q4"
MAPS = "/mnt/nvme/strata-data/qdh/align1/maps"
ROW2 = "/mnt/nvme/strata-data/qdh/row2"
REC_QFN = "/mnt/nvme/strata-data/qdh/rec/qfn_prompts.rtr2"
PROFILE_EMPTY = "/mnt/nvme/strata-data/qdh/router/fd1/learned/profile-empty.bin"
SELECT = ["code", "docs"]
HELDOUT = ["english", "multilingual", "agent"]
DONOR_LAYER = 0
HOST_LAYER = 0
WEIGHT = "0.1"
SPEC_F = os.path.join(ROW2, "spec_f_fixed_w01.spec")
SPEC_G = os.path.join(ROW2, "spec_g_perturb_w01.spec")
UNSLOTH_CFG = os.path.join("/mnt/nvme/strata-data/qdh/rco/mainq4_check", "cfg_unsloth_gate.json")


def read_spec_lines(path):
    return [l.rstrip("\n") for l in open(path, encoding="utf-8") if l.strip()]


def write_spec(path, template, expert):
    out = []
    seen = False
    for line in read_spec_lines(template):
        if line.startswith("donor_expert "):
            out.append("donor_expert %d" % expert)
            seen = True
        else:
            out.append(line)
    if not seen:
        raise SystemExit("%s: no donor_expert line" % template)
    out.insert(1, "# layer 0 donor selection: donor expert %d (template %s)" % (expert, os.path.basename(template)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def check_maps_shapes(num_experts):
    """The donor-to-host and host-to-donor map shapes (npy headers): fwd_W [2048,2560], bwd_W [2560,2048]."""
    import numpy as np
    shapes = {}
    for name in ("fwd_W", "fwd_in_mean", "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean"):
        a = np.load(os.path.join(MAPS, "a00_b00_%s.npy" % name), mmap_mode="r")
        shapes[name] = (tuple(a.shape), str(a.dtype))
    want = {"fwd_W": (2048, 2560), "bwd_W": (2560, 2048), "fwd_in_mean": (2048,), "fwd_out_mean": (2560,),
            "bwd_in_mean": (2560,), "bwd_out_mean": (2048,)}
    for k, (shape, dt) in shapes.items():
        if shape != want[k] or dt != "float32":
            raise SystemExit("map %s is %s %s, want %s float32" % (k, shape, dt, want[k]))
    if num_experts != 512:
        raise SystemExit("donor pack holds %d experts, expected 512 (native_experts.txt header)" % num_experts)
    return shapes


def cmd_discover(a):
    sys.path.insert(0, os.path.join(REPO, "tools", "qdh"))
    import numpy as np
    import align  # reuses the RTR2 reader of the QDH recorder (read_rtr2, ids_of); nothing re-implemented
    rec = align.read_rtr2(a.rec, a.H)
    if a.layer not in rec:
        raise SystemExit("layer %d not in %s" % (a.layer, a.rec))
    n = sum(c for _, c, _ in rec[a.layer]["chunks"])
    idx = np.arange(n)
    ids = align.ids_of(rec, a.layer, idx)
    counts = np.bincount(ids.ravel(), minlength=a.experts)[: a.experts]
    order = sorted(range(a.experts), key=lambda e: (-int(counts[e]), e))
    top = order[: a.top]
    rest = [e for e in range(a.experts) if e not in top]
    rng = random.Random(a.seed)
    rnd = sorted(rng.sample(rest, a.random))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "discovery_counts.tsv"), "w") as f:
        f.write("expert\tpicks\n")
        for e in order:
            f.write("%d\t%d\n" % (e, int(counts[e])))
    choices = {"rule": "top-%d donor experts by the QFN layer-0 router picks on %s (all requests, k=%d); ties by lower id"
                       % (a.top, os.path.basename(a.rec), rec["k"]),
               "discovery_rows": int(n), "requests": int(len(set(rec[a.layer]["req"].tolist()))),
               "random": "random.Random(%d).sample of the other experts, %d of them" % (a.seed, a.random),
               "rule_experts": top, "random_experts": rnd, "rule_picks": [int(counts[e]) for e in top],
               "num_experts": a.experts}
    json.dump(choices, open(os.path.join(a.out, "choices.json"), "w"), indent=1)
    print(json.dumps(choices))


def cmd_specs(a):
    experts = [int(x) for x in a.experts.split(",") if x != ""]
    check_maps_shapes(512)
    os.makedirs(os.path.join(a.out, "specs"), exist_ok=True)
    for e in experts:
        write_spec(os.path.join(a.out, "specs", "fixed_e%d.spec" % e), SPEC_F, e)
    if a.permuted is not None:
        write_spec(os.path.join(a.out, "specs", "perm_e%d.spec" % a.permuted), SPEC_G, a.permuted)
    print("specs written: %d fixed%s" % (len(experts), "" if a.permuted is None else " + 1 permuted"))


def cmd_cfg(a):
    cfg = json.load(open(UNSLOTH_CFG, encoding="utf-8-sig"))
    os.makedirs(a.out, exist_ok=True)
    shutil.copyfile(PROFILE_EMPTY, os.path.join(a.out, "profile-empty.bin"))   # a copy: the live file is only read
    args = cfg["args"]
    for i, x in enumerate(args):
        if x == "--expert-profile":
            args[i + 1] = os.path.join(a.out, "profile-empty.bin")
        if x == "--expert-profile-save":
            args[i + 1] = os.path.join(a.out, "profile-learned-unused.bin")
    cfg["_note"] = "copy of cfg_unsloth_gate.json; profile paths moved into the l0_select folder (live folder not written)"
    json.dump(cfg, open(os.path.join(a.out, "cfg.json"), "w"), indent=1)
    print("cfg written: %s" % os.path.join(a.out, "cfg.json"))


def cmd_pick(a):
    sys.path.insert(0, os.path.join(Q4, "tools"))
    import quant_quality as Q  # the existing scorer's reader and logprob fields (read_run)
    ref = Q.read_run(os.path.join(a.out, "arms", a.ref, "run.tsv"))
    res = {}
    for arm in a.arms.split(","):
        run = Q.read_run(os.path.join(a.out, "arms", arm, "run.tsv"))
        d, n = 0.0, 0
        for seg in SELECT:
            for pos, (t, lp, _, _) in ref[seg].items():
                if pos in run[seg]:
                    d += (-run[seg][pos][1]) - (-lp)   # NLL(arm) - NLL(ref) at this position
                    n += 1
        res[arm] = {"select_positions": n, "select_mean_dNLL": d / max(n, 1)}
    best = min(res, key=lambda k: res[k]["select_mean_dNLL"])
    json.dump({"best": best, "table": res, "rule": "lowest selection-part mean NLL change vs the no-row arm"},
              open(os.path.join(a.out, "best.json"), "w"), indent=1)
    print("best %s" % best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("discover")
    d.add_argument("--rec", default=REC_QFN)
    d.add_argument("--H", type=int, default=2560)
    d.add_argument("--layer", type=int, default=DONOR_LAYER)
    d.add_argument("--top", type=int, default=8)
    d.add_argument("--random", type=int, default=8)
    d.add_argument("--seed", type=int, default=20251216)
    d.add_argument("--experts", type=int, default=512)
    d.add_argument("--out", required=True)
    s = sub.add_parser("specs")
    s.add_argument("--out", required=True)
    s.add_argument("--experts", required=True)
    s.add_argument("--permuted", type=int, default=None)
    c = sub.add_parser("cfg")
    c.add_argument("--out", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default="A0")
    p.add_argument("--arms", required=True)
    a = ap.parse_args()
    {"discover": cmd_discover, "specs": cmd_specs, "cfg": cmd_cfg, "pick": cmd_pick}[a.cmd](a)


if __name__ == "__main__":
    main()
