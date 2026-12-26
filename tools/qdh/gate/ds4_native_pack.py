#!/usr/bin/env python3
"""ds4_native_pack.py - the donor row's native_experts.txt for a ds4-format pack (no native_experts.txt).

The ds1214 pack (DeepSeek-V4.1-Flash-1214, ds4 format: ds4.txt + tensors.txt) carries no native_experts.txt, and the
QDH donor row (src/qdh/row.cpp) reads its donor experts through one: a line per layer,
"layer gu_type d_type offset blob gate_off up_off down_off shard", with the three GGUF offsets and the shard each role
lives in.  This writes that file from tensors.txt: gate = experts.E.w1.weight, up = experts.E.w3.weight,
down = experts.E.w2.weight, each role's expert 0 offset and the per-expert byte count (the roles are contiguous per
layer - checked here), the ggml type id of the layer's w1/w3 (gu) and w2 (d), and the shard names from the pack's
"file N <name>" lines (one name when all three roles share a shard, "gate,up,down" when they do not).

    python3 ds4_native_pack.py /mnt/nvme/strata-data/packs/ds1214 > native_experts.txt

The pack's swiglu_limit (ds4.txt) is printed to stderr as a comment-worthy note: the DS engine clamps the gate to it
before silu, the row's native_expert_forward does silu(gate)*up unclamped (friction, reported with baby step 16).
"""
import os
import sys

# ggml type ids (ggml/include/ggml.h), the ones this pack uses
TYPE_ID = {"BF16": 30, "F32": 0, "Q4_K": 12, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_M": 29, "Q3_K": 10,
           "Q5_K": 14, "Q8_0": 8}


def read_pack(pack_dir):
    files = {}
    tensors = {}   # name -> (type, file_idx, offset, bytes, dims)
    kv = {}
    with open(os.path.join(pack_dir, "tensors.txt")) as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            if w[0] == "file":
                files[int(w[1])] = w[2]
            elif w[0] == "t":
                tensors[w[1]] = (w[2], int(w[3]), int(w[4]), int(w[5]), tuple(int(x) for x in w[6:]))
    ds4 = os.path.join(pack_dir, "ds4.txt")
    if os.path.exists(ds4):
        with open(ds4) as f:
            for line in f:
                w = line.split()
                if len(w) >= 2 and not w[0].startswith("#"):
                    kv[w[0]] = w[1]
    return files, tensors, kv


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pack_dir = sys.argv[1]
    files, tensors, kv = read_pack(pack_dir)
    n_layers = int(kv.get("num_hidden_layers", "40"))
    n_expert = int(kv.get("expert_count", kv.get("n_expert", "0")))
    if n_expert == 0:
        # count the experts of layer 0
        n_expert = sum(1 for name in tensors if name.startswith("layers.0.ffn.experts.") and name.endswith(".w1.weight"))
    print(f"# strata native experts v4: {os.path.basename(pack_dir)} (n_expert {n_expert})", file=sys.stderr)
    lim = kv.get("swiglu_limit")
    if lim:
        print(f"# note: the pack's swiglu_limit is {lim}; the DS engine clamps the gate to it before silu, the row's "
              f"native_expert_forward does silu(gate)*up unclamped", file=sys.stderr)

    out = [f"# strata native experts v4: {os.path.basename(pack_dir)} (n_expert {n_expert})"]
    for L in range(n_layers):
        roles = {}
        for role, suffix in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
            t0 = tensors.get(f"layers.{L}.ffn.experts.0.{suffix}.weight")
            if t0 is None:
                sys.exit(f"layer {L}: no experts.0.{suffix}.weight in tensors.txt")
            typ, f0, off0, bytes0, dims0 = t0
            # every expert of the role: same type, same byte count, contiguous from expert 0's offset
            for e in range(n_expert):
                t = tensors.get(f"layers.{L}.ffn.experts.{e}.{suffix}.weight")
                if t is None:
                    sys.exit(f"layer {L}: no experts.{e}.{suffix}.weight")
                if t[0] != typ or t[3] != bytes0:
                    sys.exit(f"layer {L} expert {e} {suffix}: type/bytes differ from expert 0 ({t[0]} {t[3]} vs {typ} {bytes0})")
                if t[2] != off0 + e * bytes0:
                    sys.exit(f"layer {L} expert {e} {suffix}: offset {t[2]} is not contiguous ({off0} + {e}*{bytes0})")
            roles[role] = (typ, f0, off0, bytes0)
        gu_typ = roles["gate"][0]
        d_typ = roles["down"][0]
        if gu_typ != roles["up"][0]:
            sys.exit(f"layer {L}: gate and up types differ ({gu_typ} vs {roles['up'][0]})")
        if gu_typ not in TYPE_ID or d_typ not in TYPE_ID:
            sys.exit(f"layer {L}: type {gu_typ}/{d_typ} has no ggml id here")
        blob = roles["gate"][3] + roles["up"][3] + roles["down"][3]
        shards = []
        for role in ("gate", "up", "down"):
            f = roles[role][1]
            if f not in files:
                sys.exit(f"layer {L} {role}: shard file {f} is not named in tensors.txt")
            shards.append(files[f])
        shard = shards[0] if len(set(shards)) == 1 else ",".join(shards)
        out.append(f"{L} {TYPE_ID[gu_typ]} {TYPE_ID[d_typ]} {roles['gate'][2]} {blob} "
                   f"{roles['gate'][2]} {roles['up'][2]} {roles['down'][2]} {shard}")
    print("\n".join(out))


if __name__ == "__main__":
    main()