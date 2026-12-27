"""d2_map.py - QDH baby step 18 (fixed in baby step 22): the maps translate the donor's D2 into the host's space (offline, CPU, read-only on the input).

    /usr/bin/python3 tools/qdh/d2_map.py --capture DIR --spec SPEC [--out DIR] [--host-gguf GLOB]

What it does, per D2 record (the donor's router top-k on the mapped input, baby step 17's D stream):

  The row's donor router already runs on q = fwd(x) (src/qdh/row.cpp compute()), so the recorded D2 logits ARE the
  donor's logits on the mapped input.  Baby step 18 reconstructed q as the minimum-norm solution of W_d[ids] q =
  logits and ran the q -> bwd -> fwd round trip; with a noise-level map the round trip adds noise on top of the raw
  logits and the mapped selection collapsed to the SAME host experts on every row (window A: 1 distinct mapped_id
  tuple over 297 rows, mapped top-1 logit std 0.0002).  The fix (baby step 22, the plan's): no round trip.

  1. The mapped router, the chooser's donor design (docs/DESIGN-router.md section 15): the donor's router rows mapped
     into host space by the forward/input map, r_j = fwd_W w_j (each donor expert's score on a host input x is
     r_j . (x - fwd_in_mean) + w_j . fwd_out_mean, which equals the donor's own logit w_j . q(x) when the map is
     exact).  The donor -> host expert matching: each donor expert's mapped row against the host's router rows, by
     cosine (blk.<host_layer>.ffn_gate_inp.weight).
  2. The mapped selection: the donor's actual picks (the record's raw ids) mapped to host expert ids by that
     matching - mapped_ids = match[raw_ids] - and the donor's own logits, unchanged - mapped_logits = raw_logits.
     The per-row variation lives in the raw picks: the donor's top-1 varies across the dense replay's rows (192
     distinct over 1320 records, scan2_report.json), so the mapped selections vary per row too.
  3. The host layer: the D2 record's own "host_layer" meta (baby step 22's engine fix records the row's host layer),
     falling back to the spec's for records written before the fix.

Output: a capture directory (default <capture>/mapped) holding every record of the source ring - the D records
copied as they are, and each D2 record extended with the arrays ids_map/logits_map (the mapped selection) and the meta
"mapped" ({tag, host_layer, donor_layer, top_n, host_experts, donor_experts}) - so baby step 19/23 can join D and
mapped D2 on (reply, ord, layer) and compare the host's picks with the donor's mapped picks per layer.  The source is
not changed; a rerun REPLACES the output's earlier segments (baby step 18's rerun left a second .cap beside the first
and the reader saw duplicate rows).

The maps are the row's (the spec's fwd_*/bwd_* paths); the router rows come from the GGUFs (the donor's
blk.<donor_layer>.ffn_gate_inp.weight [NE][Q], the host's blk.<host_layer>.ffn_gate_inp.weight [H][NE]), read with
tools/layer_table.py's reader (the same as expert_probe).  Nothing is keyed to a model name: widths and expert
counts come from the tensors and the maps.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "serve"))
sys.path.insert(0, os.path.join(HERE, ".."))
import capture_format as cf  # noqa: E402
import capture_read as cr  # noqa: E402
import layer_table as lt  # noqa: E402

DEFAULT_HOST_GGUF = "/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-0000*.gguf"


def read_spec(path: str) -> dict:
    """The row's spec (key value lines, # comments): the maps' paths, the layers, donor_top_n, the donor's shard dir."""
    kv = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        k, _, v = line.partition(" ")
        kv[k] = v.strip()
    for k in ("host_layer", "donor_layer", "donor_top_n", "fwd_W", "fwd_in_mean", "fwd_out_mean",
              "bwd_W", "bwd_in_mean", "bwd_out_mean", "donor_shard_dir"):
        if k not in kv:
            sys.exit("d2_map: the spec has no '" + k + "'")
    return kv


# the dtypes of the records this tool reads and writes (the D/D2 arrays: int32 ids, float32 logits)
_DT = {"ids": "i4", "logits": "f4", "ids_map": "i4", "logits_map": "f4"}


def encode(kind: str, meta: dict, arrays: dict) -> bytes:
    """One record with capture_format's writer, the arrays' dtypes from _DT (iter_records drops them)."""
    return cf.encode_record(kind, meta, {n: (_DT[n], a) for n, a in arrays.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True, help="the capture ring with the D2 records (baby step 17's run)")
    ap.add_argument("--spec", required=True, help="the row's spec (the maps' paths, the layers, donor_top_n)")
    ap.add_argument("--out", default=None, help="output capture directory (default: <capture>/mapped)")
    ap.add_argument("--host-gguf", default=DEFAULT_HOST_GGUF, help="the host's GGUF glob (the host's router rows)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.capture, "mapped")

    spec = read_spec(args.spec)
    host_layer, donor_layer = int(spec["host_layer"]), int(spec["donor_layer"])
    top_n = int(spec["donor_top_n"])

    # the maps (the row's own), float64 for the arithmetic: the forward map builds the mapped router rows
    F = np.load(spec["fwd_W"]).astype(np.float64)            # [H][Q]: host router input -> donor router input
    f_mi, f_mo = np.load(spec["fwd_in_mean"]).astype(np.float64), np.load(spec["fwd_out_mean"]).astype(np.float64)
    H, Q = F.shape                                           # 2048, 5120

    # the router rows: the donor's [NE][Q], the host's [NE][H] (layer_table's reader, as expert_probe)
    deq_d = lt.make_deq(lt.tensor_table(os.path.join(spec["donor_shard_dir"], "*.gguf")))
    W_d = deq_d("blk.%d.ffn_gate_inp.weight" % donor_layer).reshape(-1, Q).astype(np.float64)   # [NE_d][Q]
    deq_h = lt.make_deq(lt.tensor_table(args.host_gguf))
    W_h = deq_h("blk.%d.ffn_gate_inp.weight" % host_layer).reshape(-1, H).astype(np.float64)    # [NE_h][H]
    NE_d, NE_h = W_d.shape[0], W_h.shape[0]
    print(f"donor router [{NE_d}][{Q}] (layer {donor_layer}), host router [{NE_h}][{H}] (layer {host_layer}), "
          f"maps fwd [{H}][{Q}], donor_top_n {top_n}")

    # the mapped router rows in host space (the chooser's donor design): r_j = F w_j, and the row's own bias w_j . f_mo
    R = F @ W_d.T                                  # [H][NE_d], column j is donor expert j's mapped row

    # the donor -> host expert matching: each donor expert's mapped row against the host's router rows, by cosine
    Rn = R / np.linalg.norm(R, axis=0, keepdims=True)
    Vn = W_h / np.linalg.norm(W_h, axis=1, keepdims=True)
    cos = (Rn.T @ Vn.T)                            # [NE_d][NE_h]
    match = cos.argmax(axis=1)                     # donor expert -> host expert id
    match_cos = cos.max(axis=1)
    print(f"donor->host row matching: cos mean {match_cos.mean():.3f} min {match_cos.min():.3f} "
          f"(distinct host experts matched: {len(set(match.tolist()))} of {NE_h})")

    # the D2 records, and the D records (copied through so the output ring stands alone for baby step 19)
    d2s = [r for r in cr.iter_records(args.capture, kinds={"D2"})]
    ds = [r for r in cr.iter_records(args.capture, kinds={"D"})]
    if not d2s:
        sys.exit("d2_map: no D2 records in " + args.capture)
    tag = os.path.basename(spec["fwd_W"]).rsplit("_fwd_W", 1)[0]

    # one output segment: the source's fingerprint and model, the D records as they are, the D2 records extended.
    # A rerun replaces the output's earlier segments (baby step 22: the old rerun left a second .cap beside the
    # first, and the reader saw every row twice).
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(out)):
        if name.startswith("eng-") and (name.endswith(".cap") or name.endswith(".part")):
            os.remove(os.path.join(out, name))
            print(f"removed the earlier segment {name} (this rerun replaces it)")
    src_header = cr.read_segment_header(d2s[0]["segment"])
    seg = cf.encode_header(src_header.get("fingerprint", ""), src_header.get("model", "") + "-mapped", 0, time.time())
    seg_path = os.path.join(out, "eng-%d-00000000.cap" % os.getpid())
    with open(seg_path, "wb") as f:
        f.write(seg)
        for r in ds:
            f.write(encode("D", dict(r["meta"]), r["arrays"]))
        n_recs = 0
        same_rank = 0          # records whose mapped top-1 host id equals the raw donor id at rank 0
        raw_ids_max = mapped_ids_max = -1
        tuples = collections.Counter()   # the mapped id tuples, for the per-row variation report
        no_host_layer = 0
        for r in d2s:
            meta, arrays = r["meta"], r["arrays"]
            ids = np.asarray(arrays["ids"], dtype=np.int64)
            n = len(ids)
            raw_ids_max = max(raw_ids_max, int(ids.max()))
            # the mapped selection: the donor's actual picks mapped to host ids by the row matching, the donor's
            # own logits unchanged (no q -> bwd -> fwd round trip: the recorded logits ARE the donor's on the input)
            mapped_ids = match[ids].astype(np.int32)
            mapped_lg = arrays["logits"]
            tuples[tuple(int(x) for x in mapped_ids)] += 1
            mapped_ids_max = max(mapped_ids_max, int(mapped_ids.max()))
            if int(mapped_ids[0]) == int(ids[0]):
                same_rank += 1
            # the host layer: the record's own meta (baby step 22's engine fix), the spec's for older records
            hl = meta.get("host_layer")
            if hl is None:
                hl, no_host_layer = host_layer, no_host_layer + 1
            m = {k: v for k, v in meta.items() if k != "arrays"}
            m["mapped"] = {"tag": tag, "host_layer": int(hl), "donor_layer": donor_layer, "top_n": top_n,
                           "host_experts": NE_h, "donor_experts": NE_d}
            f.write(encode("D2", m, {"ids": arrays["ids"], "logits": arrays["logits"],
                                     "ids_map": mapped_ids, "logits_map": mapped_lg}))
            n_recs += 1

    top3 = tuples.most_common(3)
    print(f"wrote {seg_path}: {n_recs} mapped D2 records + {len(ds)} D records copied")
    print(f"checks: raw ids max {raw_ids_max} (< {NE_d}), mapped ids max {mapped_ids_max} (< {NE_h})")
    print(f"per-row variation: {len(tuples)} distinct mapped_id tuples over {n_recs} records "
          f"(window A's round trip gave 1); most common: " +
          ", ".join("%s x%d" % (list(t), c) for t, c in top3))
    print(f"the mapped top-1 host id equals the raw donor id at rank 0 in {same_rank} of {n_recs} records")
    if no_host_layer:
        print(f"note: {no_host_layer} record(s) carry no host_layer meta (pre-baby-step-22 engine); the spec's "
              f"host_layer {host_layer} was used for them")


if __name__ == "__main__":
    main()