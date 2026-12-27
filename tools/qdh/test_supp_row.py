#!/usr/bin/env python3
"""test_supp_row.py - baby step 27: the supported-map row's reference path, on tiny shapes (no GPU, no donor pack).

Builds a tiny donor (GGUF metadata + expert bytes + router), a supported map [H + pca_d, Q] with its means and a PCA
basis, and random host states + donor states; then checks row_y's supp path against the formula the engine's k_smap +
host projection run: q = (concat(x, (donor_state - mu) @ V) - in_mean) @ W + out_mean, the donor router's picks, the
experts, the bwd map.  Also checks check_dump's state gathering (donor_idx.bin + state_L.bin by position).
"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import row_ref as R

rng = np.random.default_rng(11)
H, Q, F, NE, NL, K, P = 8, 12, 6, 4, 1, 2, 3   # host width, donor width, FFN, experts, layers, picks, PCA width
DIN = H + P

with tempfile.TemporaryDirectory(prefix="qdh_supp_") as tmp:
    # the tiny donor: one expert's bytes + a router, in one shard
    gate = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
    up = rng.standard_normal((NE, F, Q)).astype(np.float32) * 0.5
    down = rng.standard_normal((NE, Q, F)).astype(np.float32) * 0.5
    rW = rng.standard_normal((NE, Q)).astype(np.float32) * 0.5
    raw = gate.astype("<f4").tobytes() + up.astype("<f4").tobytes() + down.astype("<f4").tobytes()
    g_bytes = gate.size * 4
    base = R.write_meta_gguf(os.path.join(tmp, "one.gguf"), "qwen35moe", NL + 1, Q, F, NE, raw,
                             router=("blk.0.ffn_gate_inp.weight", rW), nextn=1)
    with open(os.path.join(tmp, "native_experts.txt"), "w") as f:
        f.write("# strata native experts v4: test pack (n_expert %d)\n" % NE)
        f.write("0 0 0 0 %d %d %d %d one.gguf\n" % (raw and 2 * (F * Q * 4) + Q * F * 4, base, base + g_bytes, base + 2 * g_bytes))

    def save(name, a):
        np.save(os.path.join(tmp, name), a.astype(np.float32))
        return os.path.join(tmp, name)

    W = rng.standard_normal((DIN, Q)).astype(np.float32) * 0.3
    in_mean = rng.standard_normal(DIN).astype(np.float32) * 0.1
    out_mean = rng.standard_normal(Q).astype(np.float32) * 0.1
    mu = rng.standard_normal(Q).astype(np.float32) * 0.1
    Vm = rng.standard_normal((Q, P)).astype(np.float32) * 0.3
    paths = dict(supp_W=save("sW.npy", W), supp_in_mean=save("sim.npy", in_mean), supp_out_mean=save("som.npy", out_mean),
                 supp_pca_mu=save("smu.npy", mu), supp_pca_V=save("sV.npy", Vm),
                 donor_pack=tmp, donor_shard_dir=tmp)
    spec = dict(host_layer=0, donor_layer=0, donor_expert=-1, donor_n_embd=Q, donor_n_ff=F, donor_n_expert=NE,
                donor_top_n=K, donor_renorm=1, donor_experts=[0, 1], donor_resident=0, donor_profile="",
                weight=0.5, donor_native="", fwd_W=save("fw.npy", rng.standard_normal((H, Q)) * 0.3),
                fwd_in_mean=save("fi.npy", np.zeros(H)), fwd_out_mean=save("fo.npy", np.zeros(Q)),
                bwd_W=save("bw.npy", rng.standard_normal((Q, H)) * 0.3), bwd_in_mean=save("bi.npy", np.zeros(Q)),
                bwd_out_mean=save("bo.npy", np.zeros(H)), fwd_rank=0, bwd_rank=0, loop_pass=1, replace=1, **paths)
    spec_path = os.path.join(tmp, "row.spec")
    with open(spec_path, "w") as f:
        f.write("host_layer 0\ndonor_layer 0\ndonor_top_n %d\ndonor_experts 0,1\ndonor_renorm 1\nweight 0.5\n"
                "donor_pack %s\ndonor_shard_dir %s\nfwd_W %s\nfwd_in_mean %s\nfwd_out_mean %s\nbwd_W %s\nbwd_in_mean %s\nbwd_out_mean %s\n"
                "loop_pass 1\nreplace 1\nsupp_W %s\nsupp_in_mean %s\nsupp_out_mean %s\nsupp_pca_mu %s\nsupp_pca_V %s\n"
                "donor_state_dir %s\n" % (K, tmp, tmp, spec["fwd_W"], spec["fwd_in_mean"], spec["fwd_out_mean"],
                                          spec["bwd_W"], spec["bwd_in_mean"], spec["bwd_out_mean"],
                                          spec["supp_W"], spec["supp_in_mean"], spec["supp_out_mean"],
                                          spec["supp_pca_mu"], spec["supp_pca_V"], tmp))

    sp = R.load_spec(spec_path)
    row = R.load_row(sp, H)
    assert row["supp"] is not None
    n = 3
    x = rng.standard_normal((n, H)).astype(np.float32)
    dstate = rng.standard_normal((n, Q)).astype(np.float32) * 2.0
    row["log"] = []
    y = R.row_y(row, x, dstate)
    # the formula, by hand
    dpc = (dstate - mu) @ Vm
    q = (np.hstack([x, dpc]) - in_mean) @ W + out_mean
    logits = q @ rW.T
    picks = np.argsort(-logits, axis=1)[:, :K]
    p = np.take_along_axis(np.exp(logits - logits.max(1, keepdims=True)), picks, 1)
    p /= p.sum(1, keepdims=True)
    ye = np.zeros((n, Q), np.float32)
    for t in range(n):
        for k in range(K):
            e = picks[t, k]
            if e not in (0, 1):   # outside the candidate set: the reference weights it 0
                continue
            g = gate[e].astype(np.float32); u = up[e].astype(np.float32); d = down[e].astype(np.float32)
            go = q[t] @ g.T
            h = go / (1 + np.exp(-go)) * (q[t] @ u.T)
            ye[t] += p[t, k] * (h @ d.T)
    y_ref = ye @ np.load(spec["bwd_W"])   # the bwd map's means are zero in this test
    err = np.max(np.abs(y - y_ref))
    print("row_y supp path: max |y - hand formula| = %.3e (|y| max %.3f)" % (err, np.max(np.abs(y))))
    assert err < 2e-3, err

    # check_dump's state gathering: a dump whose y is the reference's, with states at positions 5, 6, 7
    os.makedirs(os.path.join(tmp, "states"), exist_ok=True)
    donor_idx = np.arange(100, dtype=np.int32)
    donor_idx.tofile(os.path.join(tmp, "states", "donor_idx.bin"))
    states = rng.standard_normal((120, Q)).astype(np.float32)
    states.tofile(os.path.join(tmp, "states", "state_L0.bin"))
    pos = [5, 6, 7]
    ds = np.stack([states[donor_idx[p]] for p in pos])
    row["log"] = []
    yd = R.row_y(row, x, ds)
    routed = rng.standard_normal((n, H)).astype(np.float32)
    pk = np.stack([row["log"][t][0] for t in range(n)]).astype(np.int32)
    wk = np.stack([row["log"][t][1] for t in range(n)]).astype(np.float32)
    dump_path = os.path.join(tmp, "dump.bin")
    R.write_dump_ref(dump_path, H, K, x, routed, yd, pk, wk)
    res = R.check_dump(dump_path, spec_path, quiet=True, state_dir=os.path.join(tmp, "states"), pos=pos)
    print("check_dump supp: worst rel %.3e, cos min %.7f, picks agree %d of %d" % (res["worst_rel"], res["min_cos"], res["picks_agree"], n))
    assert res["worst_rel"] < 1e-4 and res["min_cos"] > 0.9999 and res["picks_agree"] == n

print("supp row selftest OK")