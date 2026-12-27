#!/usr/bin/env python3
"""ds_value.py - QDH baby step 23: the DeepSeek pair's value test (Gate 1 of DESIGN-router section 14, re-measured on
this pair) and the engage signal's loss label.  The pair: host Qwen4-35B-A3B heretic L00 <-> donor DeepSeek-V4.1-Flash
L00, the refit maps (align2, tag a00_b00: held-out test R2 fwd 0.666 / bwd 0.675), the row at w=0.05 top-6 over the
dense residents (242, 35, 8, 232, 289, 260, 237, 257), router mode, renorm 1.

The old test (tools/router_grad/donor_value.py, 15-16 Dec, the Qwen3.8-Flash-Next donor at layer 47) measured the
loss change with the donor mixed in at w, first order dL ~ w g_bo . (y_hat - bo), against nulls (shuffled / mean /
zero donor) and an oracle gate, on grad1's 12,660 rows; the donor was no better than the nulls.  This is the same
measurement on this pair, written fresh (the old one's paths, its L39<->L47 pair and its Qwen3.8 expert compute are
stale; its results are in DESIGN-router 13.2).

The measurements (all on the replay2 conversations, the dense trace's 34 prompts; ds_serve.py's chat harness, the
production engine, clean routing):
  - one run per variant, each an RTR2 trace with STRATA_ROUTER_TRACE_GRAD=1: the row off (R0), the row on at
    w=0.05 and w=0.10 with ALL 384 donor experts resident (the row's y is then the full mapped top-6 mixture, y_hat),
    eight fixed-expert runs (one per resident donor expert: the row's y is that expert's mapped output, unweighted),
    and one zero run (the candidate set disjoint from every token's donor top-6, so the row's y is 0).
  - the loss of every row: the teacher-forced CE through the engine's own head chain (stage_a.py's: the GRADF
    residual after the last layer, the float32 head with the engine's roundings), per row, target = the next token.
  - the per-token first-order change with the donor mixed in at w: dL ~ w g_bo . (y_hat - bo).  g_bo (dL/dbo at the
    hooked layer, layer 0) is not recorded (the engine's GRAD records are the last layer's), so it is measured by
    finite differences through the engine itself, along the row's own directions: the fixed-expert runs give
    g_bo . (y_E - routed) per token and the zero run gives -g_bo . routed (the row's delta is g (y - routed), the
    engine's prompt hook, row.cpp / prefill.cpp's qdh_prompt_apply).  From the nine measured scalars per token, g_bo
    is reconstructed in the span of the eight mapped resident expert outputs and the host's routed output (the nine
    inner products determine it exactly on that span); every other vector's inner product (y_hat, bo, the shared
    expert's output, the host's rank-8 output) goes through that reconstruction.

Subcommands (run under a 2 GB systemd scope, CPU only, one at a time):
  rows    --trace R1.rtr2 --out DIR   per-token quantities of the layer-0 rows from the trace's prefill records:
          the host's x, top-8 ids, the routing weights (softmax over all experts, renormalised over the picks, the
          engine's route_kernel rule), the host's expert outputs Y and routed output, the shared expert's gated
          output, bo = routed + shared; the donor's q = fwd(x), its top-6 picks on q, y_hat = bwd(the renormalised
          top-6 mixture), the eight residents' mapped outputs y_E, the host's rank-8 output y8 and weight w8.
          Writes DIR/rows/*.npy (memmapped) + meta.json.
  check39 --trace R1.rtr2             the same recomputation at layer 39 against the GRAD records (the recorded w,
          y, sh, sg): the offline expert compute (layer_table.moe_routed / moe_shared on the GGUF) against the
          engine's own combine inputs.
  specs   --rows DIR --out DIR        the row specs of the runs: val_w005 / val_w010 (all resident), fix_e<E> x8
          (fixed mode), zero (disjoint candidates).
  fd      --rows DIR --runs DIR --out value.json   the value test: the per-token loss of every run from its trace's
          GRADF residual, the finite-difference g_bo, the variants (mix w=0.05/0.1, replacement, the nulls: shuffled
          - only the donor's columns are permuted - mean, zero, oracle), the totals with bootstrap intervals over
          the prompt groups, and the exact-vs-first-order check.  Gate 1 is printed.
  labels  --trace B1.rtr2 --capture DIR --on B2.logpos --off B3.logpos --out labels.npz   the engage label: the
          per-token loss with the donor row on minus off (the short-read harness's STRATA_LOGPOS runs on the same
          token stream), joined to the capture's D2 rows on (reply, ord) by the host's top-8 ids.

The donor's expert compute is row_ref.py's (the row's own CPU reference, tools/qdh/row_ref.py, DeepSeek's pack and
GGUF: the expert dequantised from native_experts.txt's offsets, silu gate/up/down, the donor router's softmax top-6,
the renormalised mixture, the bwd map).  It is checked two ways before the value test trusts it: row_ref.py check
against the engine's dump (STRATA_QDH_ROW_DUMP), and check39's host-side recomputation against the GRAD records.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))            # tools/: layer_table
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))  # tools/predictor: trace_reader
sys.path.insert(0, os.path.join(HERE, "..", "router_grad"))  # tools/router_grad: stage_a
import row_ref as rr  # noqa: E402
import trace_reader as tr  # noqa: E402

D = "/mnt/nvme/qdh_hetero"
HOST_GGUF = "/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-0000*.gguf"
HEAD_GGUF = "/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
DONOR_SHARDS = "/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K"
DONOR_PACK = "/mnt/nvme/strata-data/packs/ds1214"
DONOR_PROFILE = os.path.join(D, "row2", "expert-profile-dense.bin")
MAPS = os.path.join(D, "align2", "maps")
SPEC = os.path.join(D, "row2", "spec_router_w005.spec")     # the production row (8 residents): the dump check's spec
HOST_LAYER, DONOR_LAYER = 0, 0
H_HOST, H_DONOR = 2048, 5120
N_TOP = 6
ROUTE_CLAMP = 6.103515625e-5    # src/prefill/kernels.cu:2296 (stage_a.py's constant)
W_FD = 0.05                     # the finite-difference runs' weight


def bf16_to_f32(u):
    return tr.bf16_to_f32(u)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def f32_to_bf16_rne(x):
    import stage_a as sa
    return sa.f32_to_bf16_rne(x)


# ------------------------------------------------------------------------------------------------ host + donor models
def host_model():
    import layer_table as lt
    tens = lt.tensor_table(HOST_GGUF)
    deq = lt.make_deq(tens)
    return deq


def donor_model():
    """The donor's router, the eight residents' expert blobs and the row's maps (row_ref's readers)."""
    shards = rr.split_set(os.path.join(DONOR_SHARDS, sorted(os.listdir(DONOR_SHARDS))[0]))
    D_dims = rr.donor_dims(shards)
    W_d = rr.donor_router(shards, DONOR_LAYER, D_dims["n_expert"], D_dims["n_embd"])
    L = rr.pack_line(DONOR_PACK, DONOR_LAYER)
    residents = rr.profile_candidates(DONOR_PROFILE, DONOR_LAYER, D_dims["n_layers"], D_dims["n_expert"], 8)
    maps = dict(fwd_W=np.load(os.path.join(MAPS, "a00_b00_fwd_W.npy")).astype(np.float64),
                fwd_in=np.load(os.path.join(MAPS, "a00_b00_fwd_in_mean.npy")).astype(np.float64),
                fwd_out=np.load(os.path.join(MAPS, "a00_b00_fwd_out_mean.npy")).astype(np.float64),
                bwd_W=np.load(os.path.join(MAPS, "a00_b00_bwd_W.npy")).astype(np.float64),
                bwd_in=np.load(os.path.join(MAPS, "a00_b00_bwd_in_mean.npy")).astype(np.float64),
                bwd_out=np.load(os.path.join(MAPS, "a00_b00_bwd_out_mean.npy")).astype(np.float64))
    return D_dims, W_d, L, residents, maps


def expert_out(L, shard_dir, layer, e, q, Q, F):
    """One donor expert's output on rows q [m, Q] (row_ref's silu gate/up/down)."""
    g_, u_, d_ = rr.expert_blob(L, shard_dir, layer, e, Q, F)
    h = rr.silu(q @ g_.T) * (q @ u_.T)
    return (h @ d_.T).astype(np.float32)


# ------------------------------------------------------------------------------------------------ rows
def cmd_rows(args):
    import layer_table as lt
    import torch
    torch.set_num_threads(args.threads)
    deq = host_model()
    W_r = f32_to_bf16_rne(deq("blk.%d.ffn_gate_inp.weight" % HOST_LAYER)).reshape(-1, H_HOST).astype(np.float32)
    D_dims, W_d, L, residents, maps = donor_model()
    Q, F, NE = D_dims["n_embd"], D_dims["n_ff"], D_dims["n_expert"]
    print("host router %s; donor %d layers %d experts top-%d; residents %s" % (W_r.shape, D_dims["n_layers"], NE,
          D_dims["top_k"], residents), flush=True)

    # the trace's layer-0 prefill rows, per request, in position order
    streams = []                     # per request: (pos, tok, ids, x)
    for rec in tr.iter_records(args.trace, want_x=True, hidden=H_HOST):
        if rec["kind"] == "prefill" and rec["layer"] == HOST_LAYER:
            streams.append(dict(request=rec["request"], pos=rec["pos"], tok=rec["tok"], ids=rec["ids"].astype(np.int64),
                                x=bf16_to_f32(rec["x"])))
    streams.sort(key=lambda s: s["request"])
    n = sum(len(s["pos"]) for s in streams)
    print("%d layer-0 prefill rows over %d requests" % (n, len(streams)), flush=True)
    out = os.path.join(args.out, "rows")
    os.makedirs(out, exist_ok=True)
    mm = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(out, name + ".npy"), mode="w+", dtype=dt, shape=shape)
    X = mm("x", (n, H_HOST), np.float32)
    IDS = mm("ids", (n, 8), np.int32)
    W8 = mm("w", (n, 8), np.float32)
    Y = mm("Y", (n, 8, H_HOST), np.float32)
    ROUTED = mm("routed", (n, H_HOST), np.float32)
    SHSIG = mm("shsig", (n, H_HOST), np.float32)
    BO = mm("bo", (n, H_HOST), np.float32)
    YHAT = mm("yhat", (n, H_HOST), np.float32)
    YE = mm("yE", (n, 8, H_HOST), np.float32)
    DTOP = mm("dtop", (n, N_TOP), np.int32)
    DPROB = mm("dprob", (n, N_TOP), np.float32)
    GROUP = mm("group", (n,), np.int32)
    TOK = mm("tok", (n,), np.int32)

    s0 = 0
    pick_match_n = 0
    for gi, st in enumerate(streams):
        m = len(st["pos"])
        X[s0:s0 + m] = st["x"]
        IDS[s0:s0 + m] = st["ids"]
        GROUP[s0:s0 + m] = gi
        TOK[s0:s0 + m] = st["tok"]
        for s in range(0, m, args.block):
            e = min(m, s + args.block)
            xb = st["x"][s:e].astype(np.float32)
            idb = st["ids"][s:e]
            # the host's routing: the engine's rule (softmax over all experts, renormalised over the picks, clamped)
            lg = xb @ W_r.T
            top8 = np.argsort(-lg, axis=1, kind="stable")[:, :8]
            pick_match_n += int(np.all(np.sort(top8, 1) == np.sort(idb, 1), axis=1).sum())
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            pk = np.take_along_axis(p, idb, 1)
            S = pk.sum(1)
            w = pk / np.maximum(S, ROUTE_CLAMP)[:, None]
            W8[s0 + s:s0 + e] = w
            Yb, w2 = lt.moe_routed(deq, HOST_LAYER, xb, idb, W_r)
            Yb = Yb.numpy()
            Y[s0 + s:s0 + e] = Yb
            routed = (Yb * w[:, :, None]).sum(1)
            ROUTED[s0 + s:s0 + e] = routed
            shsig = lt.moe_shared(deq, HOST_LAYER, xb).numpy()
            SHSIG[s0 + s:s0 + e] = shsig
            BO[s0 + s:s0 + e] = routed + shsig
            # the donor: q, the top-6 picks on q, the renormalised mixture over the residents (all resident: no misses)
            qb = ((xb.astype(np.float64) - maps["fwd_in"]) @ maps["fwd_W"] + maps["fwd_out"]).astype(np.float32)
            lgd = qb @ W_d.T
            pd = np.exp(lgd - lgd.max(1, keepdims=True)); pd /= pd.sum(1, keepdims=True)
            top6 = np.argsort(-pd, axis=1, kind="stable")[:, :N_TOP]
            w6 = np.take_along_axis(pd, top6, 1)
            S6 = w6.sum(1, keepdims=True)
            c6 = w6 / np.maximum(S6, 2.0 ** -14)
            DTOP[s0 + s:s0 + e] = top6
            DPROB[s0 + s:s0 + e] = c6
            # y_hat: the renormalised top-6 mixture over the donor's own picks (all 384 resident in the value spec),
            # mixed in the donor's space (the bwd map is affine, so mixing then mapping equals mapping then mixing).
            # Each block dequantises every expert it picks once (the cache is per block: its arrays are the block's rows).
            yhat = np.zeros((e - s, Q), np.float32)
            for uid in np.unique(top6):
                rows = np.column_stack(np.where(top6 == uid))
                rws, cols = rows[:, 0], rows[:, 1]
                ye = expert_out(L, DONOR_SHARDS, DONOR_LAYER, int(uid), qb[rws], Q, F)
                np.add.at(yhat, rws, c6[rws, cols][:, None] * ye)
            YHAT[s0 + s:s0 + e] = ((yhat.astype(np.float64) - maps["bwd_in"]) @ maps["bwd_W"] + maps["bwd_out"]).astype(np.float32)
            for ri, res_e in enumerate(residents):
                ye = expert_out(L, DONOR_SHARDS, DONOR_LAYER, res_e, qb, Q, F)
                YE[s0 + s:s0 + e, ri] = ((ye.astype(np.float64) - maps["bwd_in"]) @ maps["bwd_W"] + maps["bwd_out"]).astype(np.float32)
        s0 += m
        print("request %d: %d rows (%d so far)" % (st["request"], m, s0), flush=True)
    for a in (X, IDS, W8, Y, ROUTED, SHSIG, BO, YHAT, YE, DTOP, DPROB, GROUP, TOK):
        a.flush()
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(dict(n=int(n), requests=[int(s["request"]) for s in streams], residents=[int(e) for e in residents],
                       host_layer=HOST_LAYER, donor_layer=DONOR_LAYER, top_n=N_TOP, fd_weight=W_FD,
                       pick_match=pick_match_n / n, trace=args.trace), f, indent=1)
    print("pick match (the recorded top-8 is the router's top-8 on x): %.4f" % (pick_match_n / n))
    print("wrote %s" % out, flush=True)
    return 0


def load_rows(d, keys=("x", "ids", "w", "Y", "routed", "shsig", "bo", "yhat", "yE", "dtop", "dprob", "group", "tok")):
    rd = os.path.join(d, "rows")
    meta = json.load(open(os.path.join(rd, "meta.json")))
    z = {k: np.load(os.path.join(rd, k + ".npy"), mmap_mode="r") for k in keys}
    return meta, z


# ------------------------------------------------------------------------------------------------ check39
def cmd_check39(args):
    import layer_table as lt
    import stage_a as sa
    import torch
    torch.set_num_threads(args.threads)
    deq = host_model()
    W_r = f32_to_bf16_rne(deq("blk.39.ffn_gate_inp.weight")).reshape(-1, H_HOST).astype(np.float32)
    agg = dict(chunks=0, rows=0, w_max=0.0, y_cos=[], y_rel=[], sh_cos=[], sh_rel=[], pick_match=0)
    for ch in sa.iter_chunks(args.trace, H_HOST, 4, 256):
        assert ch.layer == 39, ch.layer
        X = ch.X.astype(np.float32)
        has = ch.has_x
        lg = X[has] @ W_r.T
        ids = ch.ids[has].astype(np.int64)
        top8 = np.argsort(-lg, axis=1, kind="stable")[:, :8]
        agg["pick_match"] += int(np.all(np.sort(top8, 1) == np.sort(ids, 1), axis=1).sum())
        p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        pk = np.take_along_axis(p, ids, 1)
        w = pk / np.maximum(pk.sum(1), ROUTE_CLAMP)[:, None]
        agg["w_max"] = max(agg["w_max"], float(np.abs(w - ch.w[has].astype(np.float32)).max()))
        Yb, _ = lt.moe_routed(deq, 39, X[has], ids, W_r)
        Yb = Yb.numpy()
        Yr = ch.y[has].astype(np.float32)
        for i in range(len(Yb)):
            num = float((Yb[i] * Yr[i]).sum())
            den = float(np.linalg.norm(Yb[i]) * np.linalg.norm(Yr[i])) + 1e-30
            agg["y_cos"].append(num / den)
            agg["y_rel"].append(float(np.linalg.norm(Yb[i] - Yr[i])) / (float(np.linalg.norm(Yr[i])) + 1e-30))
        shsig = lt.moe_shared(deq, 39, X[has]).numpy()
        sh_rec = (ch.sh[has] * sigmoid(ch.sg[has])[:, None]).astype(np.float32)
        for i in range(len(shsig)):
            num = float((shsig[i] * sh_rec[i]).sum())
            den = float(np.linalg.norm(shsig[i]) * np.linalg.norm(sh_rec[i])) + 1e-30
            agg["sh_cos"].append(num / den)
            agg["sh_rel"].append(float(np.linalg.norm(shsig[i] - sh_rec[i])) / (float(np.linalg.norm(sh_rec[i])) + 1e-30))
        agg["chunks"] += 1
        agg["rows"] += int(has.sum())
        print("chunk request %d: %d rows" % (ch.request, int(has.sum())), flush=True)
    rep = dict(chunks=agg["chunks"], rows=agg["rows"], pick_match=agg["pick_match"] / max(agg["rows"], 1),
               w_max_abs_diff=agg["w_max"],
               y_cos_mean=float(np.mean(agg["y_cos"])), y_rel_mean=float(np.mean(agg["y_rel"])),
               shsig_cos_mean=float(np.mean(agg["sh_cos"])), shsig_rel_mean=float(np.mean(agg["sh_rel"])))
    with open(os.path.join(args.out, "check39.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ specs
def pool_ram_mib():
    """RAM that holds every expert of the donor layer: 384 x the layer's expert blob size in the pack (MiB, rounded up)."""
    with open(os.path.join(DONOR_PACK, "native_experts.txt")) as f:
        for line in f:
            t = line.split()
            if t and t[0] == str(DONOR_LAYER):
                return (384 * int(t[4]) >> 20) + 1
    raise SystemExit("no layer %d in the donor pack" % DONOR_LAYER)


def cmd_specs(args):
    meta, z = load_rows(args.rows, keys=("dtop",))
    dtop = np.asarray(z["dtop"])
    union = sorted(set(int(e) for e in np.unique(dtop)))
    disjoint = [e for e in range(384) if e not in set(union)][:8]
    if len(disjoint) < 8:
        raise SystemExit("the donor's top-6 covers %d experts; fewer than 8 are left for the zero run" % len(union))
    os.makedirs(args.out, exist_ok=True)
    head = ["host_layer %d" % HOST_LAYER, "donor_layer %d" % DONOR_LAYER,
            "donor_pack %s" % DONOR_PACK, "donor_shard_dir %s" % DONOR_SHARDS,
            "fwd_W %s/a00_b00_fwd_W.npy" % MAPS, "fwd_in_mean %s/a00_b00_fwd_in_mean.npy" % MAPS,
            "fwd_out_mean %s/a00_b00_fwd_out_mean.npy" % MAPS, "bwd_W %s/a00_b00_bwd_W.npy" % MAPS,
            "bwd_in_mean %s/a00_b00_bwd_in_mean.npy" % MAPS, "bwd_out_mean %s/a00_b00_bwd_out_mean.npy" % MAPS]

    def write(name, lines):
        p = os.path.join(args.out, name)
        with open(p, "w") as f:
            f.write("\n".join(["# (baby step 23) the value test's row"] + lines + head) + "\n")
        print("wrote %s" % p)
    for w, tag in ((0.05, "w005"), (0.10, "w010")):
        # any of the 384 may be picked, so the row is a pool row (experts in RAM, computed by the CPU pool): the same top-6,
        # renormalised. 384 candidates on the card would need ~18 GB of VRAM and ~36 GB of RAM to build.
        write("spec_val_%s.spec" % tag, ["pick router", "topk %d" % N_TOP, "scale renorm",
              "pool_ram_mib %d" % pool_ram_mib(), "weight %g" % w])
    for e in meta["residents"]:
        write("spec_fix_e%d.spec" % e, ["donor_expert %d" % e, "weight %g" % W_FD])
    write("spec_zero.spec", ["donor_top_n %d" % N_TOP, "donor_experts %s" % " ".join(map(str, disjoint)),
          "donor_renorm 1", "weight %g" % W_FD])
    print("the donor's top-6 covers %d distinct experts over the rows; the zero run's candidates: %s" % (len(union), disjoint))
    with open(os.path.join(args.out, "zero_candidates.json"), "w") as f:
        json.dump(dict(union=union, disjoint=disjoint), f, indent=1)
    return 0


# ------------------------------------------------------------------------------------------------ the losses
def run_losses(trace: str, head, wts, threads: int):
    """The teacher-forced CE of every row of a trace's GRAD records: stage_a's head chain (the GRADF residual, the
    float32 head with the engine's roundings), per row, target = the next token (the last row of a chunk has none)."""
    import stage_a as sa
    import torch
    torch.set_num_threads(threads)
    out = {}
    for ch in sa.iter_chunks(trace, H_HOST, 4, 256):
        tgt_np, mask = sa.targets(ch)
        with torch.no_grad():
            cache = sa.head_forward(torch.as_tensor(ch.R, dtype=torch.float32), head, True, wts)
            lse, tl = sa.lse_target(cache["mq"], torch.as_tensor(tgt_np, dtype=torch.long), head, torch.float32)
            loss = (lse - tl).double().numpy()
        for i in range(ch.n):
            out[(ch.request, int(ch.pos[i]))] = (float(loss[i]) if mask[i] > 0 else None, int(ch.tok[i]))
    return out


def cmd_fd(args):
    import stage_a as sa
    meta, z = load_rows(args.rows)
    n = meta["n"]
    runs = dict(r.split("=", 1) for r in args.runs)        # NAME=trace
    need = ["R0", "R005", "R010", "RZ"] + ["RE%d" % e for e in meta["residents"]]
    missing = [k for k in need if k not in runs]
    if missing:
        raise SystemExit("missing runs: %s" % missing)
    import torch
    head = sa.GgufHead(HEAD_GGUF, hc_bf16=True)
    wts = head.tensors(torch.float32)
    # the losses of every run, cached next to the result file (Claude's note d): a failure after them must not cost the 20 minutes.
    # The cache records the runs it was made from and is only reused when they match.
    cache = os.path.splitext(args.out)[0] + "_losses.npz"
    L = {}
    if os.path.exists(cache):
        zc = np.load(cache, allow_pickle=True)
        have = dict(zc["runs"].tolist())
        want = {name: runs[name] for name in need if name in runs}
        if have != want:
            print("loss cache %s is from different runs (%s vs %s), recomputing" % (cache, have, want), flush=True)
        else:
            keys0 = list(zip(zc["req"].tolist(), zc["pos"].tolist()))
            L = {name: {k: (float(zc[name][i]), 0) for i, k in enumerate(keys0)} for name in zc.files
                 if name not in ("keys", "req", "pos", "runs")}
            print("losses loaded from %s" % cache, flush=True)
    if not L:
        for name, trace in runs.items():
            if name not in need:
                continue
            print("losses of run %s (%s)..." % (name, trace), flush=True)
            L[name] = run_losses(trace, head, wts, args.threads)
        keys0 = sorted(L["R0"].keys())
        np.savez(cache, req=np.array([k[0] for k in keys0]), pos=np.array([k[1] for k in keys0]),
                 runs=np.array(sorted(((name, runs[name]) for name in need if name in runs), key=lambda p: p[0])),
                 **{name: np.array([L[name][k][0] if L[name][k][0] is not None else np.nan for k in keys0]) for name in L})
        print("losses cached to %s" % cache, flush=True)
    # the row set: R0's rows, in trace order (request, pos); every run must have the same rows
    keys = sorted(L["R0"].keys(), key=lambda kp: (kp[0], kp[1]))
    idx = {k: i for i, k in enumerate(keys)}
    for name in need:
        if set(L[name].keys()) != set(keys):
            raise SystemExit("run %s has different rows than R0 (%d vs %d)" % (name, len(L[name]), len(keys)))
    loss = {name: np.array([L[name][k][0] if L[name][k][0] is not None else np.nan for k in keys], np.float64) for name in need}
    # the rows' group: the rows cache is in trace order (requests in meta order, positions in order); R0's keys are
    # (request, pos) sorted, which is the same order (checked below), so the cache's rows align with `keys` one to one.
    assert len(np.asarray(z["group"])) == n
    order = np.argsort(np.array([k[0] * 1000000 + k[1] for k in keys]), kind="stable")
    assert np.array_equal(order, np.arange(len(keys))), "the rows cache and R0's rows are not in the same order"
    grp = np.asarray(z["group"], np.int32)
    yhat = np.asarray(z["yhat"], np.float32)
    bo = np.asarray(z["bo"], np.float32)
    routed = np.asarray(z["routed"], np.float32)
    yE = np.asarray(z["yE"], np.float32)
    w8 = np.asarray(z["w"], np.float32)[:, 7]
    Y8 = np.asarray(z["Y"], np.float32)[:, 7]
    # the rows of the FD runs, aligned to `keys` (the same (request, pos) order)
    dL = {name: loss[name] - loss["R0"] for name in need}
    A = {("RE%d" % e): dL["RE%d" % e] / W_FD for e in meta["residents"]}
    A_Z = dL["RZ"] / W_FD
    # g_bo's measured inner products: g_bo . y_E = A_E - A_Z (A_E = g_bo.(y_E - routed), A_Z = -g_bo . routed),
    # g_bo . routed = -A_Z.  The basis: the eight mapped resident outputs and the routed output.
    B = np.concatenate([yE, routed[:, None, :]], axis=1)              # [n, 9, H]
    m = np.stack([A["RE%d" % e] - A_Z for e in meta["residents"]] + [-A_Z], axis=1)   # [n, 9]

    def gbo_v(v, beta=None):
        """g_bo . v per row, through the 9-dim reconstruction (beta solved per row from the measured inner products)."""
        Bv = np.einsum("ned,nd->ne", B, v, optimize=True)
        if beta is None:
            G = np.einsum("ned,nfd->nef", B, B, optimize=True)
            G += 1e-4 * np.eye(9)[None]
            beta = np.linalg.solve(G, m[:, :, None])[:, :, 0]
        return (beta * Bv).sum(1), beta

    Bv = lambda v: np.einsum("ned,nd->ne", B, v, optimize=True)
    a_mix, beta = gbo_v(yhat - bo)
    a_mix_routed = gbo_v(yhat - routed)[0]      # the engine's own row: bo += w (y_hat - routed)
    gbo_bo = (beta * Bv(bo)).sum(1)
    a_mean = (beta * Bv(np.broadcast_to(np.load(os.path.join(MAPS, "a00_b00_bwd_out_mean.npy")).astype(np.float64), (n, H_HOST)).astype(np.float32) - bo)).sum(1)
    a_zero = -gbo_bo
    rep = w8.astype(np.float64) * (beta * Bv(yhat - Y8)).sum(1)
    # the shuffled null: only the donor's columns move (y_hat of another row, the host's own bo stays)
    perm = np.random.default_rng(args.seed).permutation(n)
    a_sh = (beta * Bv(np.asarray(yhat[perm]))).sum(1) - gbo_bo
    oracle = np.minimum(0.0, W_FD * a_mix)

    groups = np.unique(grp)
    res = {"rows": int(n), "groups": [int(g) for g in groups], "weights": [W_FD, 0.10], "variants": {}}

    def boot(per_group):
        rng = np.random.default_rng(1)
        idx = rng.integers(0, len(per_group), size=(args.boot, len(per_group)))
        tot = per_group[idx].sum(1)
        return [float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))]

    def add(name, contrib):
        per = np.array([np.nansum(contrib[grp == g]) for g in groups])
        sm = {"total": float(np.nansum(contrib)), "by_group": [float(x) for x in per], "ci95_over_groups": boot(per)}
        res["variants"][name] = sm
        print("%-26s total %+10.2f  CI95 [%+10.2f, %+10.2f]" % (name, sm["total"], *sm["ci95_over_groups"]), flush=True)

    for w in (W_FD, 0.10):
        add("mix_w%g_donor" % w, w * a_mix)
        add("mix_w%g_shuffled" % w, w * a_sh)
        add("mix_w%g_mean" % w, w * a_mean)
        add("mix_w%g_zero" % w, w * a_zero)
        add("mix_w%g_oracle" % w, np.minimum(0.0, w * a_mix))
        add("rowdelta_w%g" % w, w * a_mix_routed)
    add("rep_donor", rep)
    add("rep_shuffled", w8.astype(np.float64) * (beta * Bv(np.asarray(yhat[perm]) - Y8)).sum(1))
    add("rep_mean", w8.astype(np.float64) * (beta * Bv(np.broadcast_to(np.load(os.path.join(MAPS, "a00_b00_bwd_out_mean.npy")).astype(np.float64), (n, H_HOST)).astype(np.float32) - Y8)).sum(1))
    add("rep_zero", -w8.astype(np.float64) * (beta * Bv(Y8)).sum(1))
    add("rep_oracle", np.minimum(0.0, rep))
    # the engine-exact measurements (the runs themselves): the row's own delta at its weight
    add("engine_row_w0.05", dL["R005"])
    add("engine_row_w0.10", dL["R010"])
    # the exact-vs-first-order check: the engine's row adds w (y_hat - routed) to bo, so its first-order prediction
    # is w g_bo . (y_hat - routed); the mix variant's (w (y_hat - bo)) is the old test's semantics, kept for comparison
    ex = {"rows": int(n)}
    for w, name in ((W_FD, "R005"), (0.10, "R010")):
        e_, p_ = dL[name], w * a_mix_routed
        ok = (np.abs(p_) > 1e-9) & np.isfinite(e_)
        ex["w%g" % w] = {"sum_exact": float(np.nansum(e_)), "sum_pred": float(np.nansum(p_)),
                         "ratio_sums": float(np.nansum(e_) / np.nansum(p_)) if np.nansum(p_) != 0 else None,
                         "median_row_ratio": float(np.median(e_[ok] / p_[ok])) if ok.any() else None,
                         "corr": float(np.corrcoef(e_[ok], p_[ok])[0, 1]) if ok.sum() > 2 else None}
    res["exact_vs_first_order"] = ex
    res["first_order_sign_share_negative"] = float((a_mix < 0).mean())
    res["gbo_reconstruction"] = {"basis": ["y_E x8", "routed"], "gram_ridge": 1e-4}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("\nGATE 1 (the DeepSeek pair, L00 <-> L00, %d rows over %d prompt groups):" % (n, len(groups)))
    for k in ("engine_row_w0.05", "rowdelta_w0.05", "engine_row_w0.10", "rowdelta_w0.1", "mix_w0.05_donor",
              "mix_w0.05_shuffled", "mix_w0.05_mean", "mix_w0.05_zero", "mix_w0.05_oracle"):
        v = res["variants"][k]
        print("  %-22s %+10.2f nats  CI95 [%+.2f, %+.2f]" % (k, v["total"], *v["ci95_over_groups"]))
    print("exact vs first order (w=0.05): %s" % json.dumps(ex["w0.05"]))
    return 0


# ------------------------------------------------------------------------------------------------ labels
def cmd_labels(args):
    # the B1 trace's streams: the prompt tokens (the layer-0 prefill records) + the reply tokens (the tokens records)
    streams = {}
    for rec in tr.iter_records(args.trace, want_x=True, hidden=H_HOST):
        if rec["kind"] == "prefill" and rec["layer"] == HOST_LAYER:
            st = streams.setdefault(rec["request"], dict(prefill=[], decode=[], dtok=[]))
            st["prefill"].append((rec["pos"], rec["tok"], rec["ids"].astype(np.int64)))
        elif rec["kind"] == "tokens":
            st = streams.setdefault(rec["request"], dict(prefill=[], decode=[], dtok=[]))
            st["dtok"].append(rec["tok"])
        elif rec["kind"] == "decode" and rec["layer"] == HOST_LAYER:
            st = streams.setdefault(rec["request"], dict(prefill=[], decode=[], dtok=[]))
            st["decode"].append(rec["ids"].astype(np.int64))
    for req, st in streams.items():
        st["prefill"].sort(key=lambda r: int(r[0][0]))
        ptok = np.concatenate([r[1] for r in st["prefill"]]) if st["prefill"] else np.zeros(0, np.int32)
        rtok = np.concatenate([t for t in st["dtok"]]) if st["dtok"] else np.zeros(0, np.int32)
        st["stream"] = np.concatenate([ptok, rtok])
        st["sids"] = np.concatenate([r[2] for r in st["prefill"]]) if st["prefill"] else np.zeros((0, 8), np.int64)
        dids = np.concatenate(st["decode"]) if st["decode"] else np.zeros((0, 8), np.int64)
        st["sids"] = np.concatenate([st["sids"], dids[:len(rtok)]])
        st["n_prompt"] = len(ptok)
    print("B1 streams: %s" % {r: (len(s["stream"]), s["n_prompt"]) for r, s in streams.items()}, flush=True)

    # the logpos runs: pos -> logprob per segment
    def read_logpos(name):
        segs = json.load(open(os.path.join(os.path.dirname(args.on), name + ".seg.json")))["segments"]
        lines = open(os.path.join(os.path.dirname(args.on), name + ".logpos")).read().splitlines()
        out = {}
        for s in segs:
            lp = {}
            for line in lines[s["first_line"]:s["end_line"]]:
                f = line.split("\t")
                lp[int(f[0])] = float(f[2])
            out[s["name"]] = lp
        return out
    on, off = read_logpos("B2"), read_logpos("B3")

    # the capture's D2 rows and their D records (the host's top-32 at the row)
    sys.path.insert(0, "/home/Projects/hotrod/Strata-living-model/serve")
    import capture_read as cr
    d2s = cr.donor_selections(args.capture)
    drec = {}
    for rec in cr.iter_records(args.capture, kinds={"D"}):
        m = rec["meta"]
        if m["layer"] == HOST_LAYER:
            drec[(m["reply"], m["ord"])] = np.asarray(rec["arrays"]["ids"], dtype=np.int64)
    print("%d D2 rows, %d layer-0 D records" % (len(d2s), len(drec)), flush=True)

    # match each row's host top-8 (the D record's first 8 ids) to a stream position
    rows = []
    unmatched = 0
    multiple = 0
    for r in d2s:
        rep, ordn = int(r["reply"]), int(r["ord"])
        d8 = drec.get((rep, ordn))
        if d8 is None:
            unmatched += 1
            continue
        # a row joins only if its expert set fits exactly one position over all streams: at layer 0 the same token tends to
        # pick the same experts, so a first-match join would give rows another position's loss
        cand = []
        for req, st in streams.items():
            sid = st["sids"]
            hit = np.flatnonzero(np.all(sid[:, :8] == d8[:8], axis=1))
            if not len(hit):   # the set match: the D record's first 8 need not be in rank order
                hit = np.flatnonzero(np.array([set(sid[i, :8].tolist()) == set(d8[:8].tolist()) for i in range(len(sid))]))
            cand += [(req, int(i)) for i in hit]
        if len(cand) > 1:
            multiple += 1
            continue
        found = (cand[0][0], cand[0][1], 1) if cand else None
        if found is None:
            unmatched += 1
            continue
        req, pos, nhit = found
        lp_on = on.get("r%d" % req) or on.get(str(req))
        lp_off = off.get("r%d" % req) or off.get(str(req))
        if lp_on is None or lp_off is None or pos >= len(streams[req]["stream"]) - 1:
            unmatched += 1
            continue
        # loss(on) - loss(off) = -logp_on + logp_off at the position whose target is this token
        rows.append(dict(reply=rep, ord=ordn, dL=float(lp_off[pos] - lp_on[pos]), req=req, pos=pos,
                         tok=int(streams[req]["stream"][pos + 1]), ambiguous=nhit > 1))
    print("joined %d of %d rows (%d unmatched, %d ambiguous)" % (len(rows), len(d2s), unmatched,
          sum(r["ambiguous"] for r in rows)), flush=True)
    print("%d rows dropped: they fit more than one position" % multiple, flush=True)
    out = dict(reply=np.array([r["reply"] for r in rows], np.int32),
               ord=np.array([r["ord"] for r in rows], np.int32),
               dL=np.array([r["dL"] for r in rows], np.float32),
               tok=np.array([r["tok"] for r in rows], np.int32))
    np.savez(args.out, **out)
    dl = out["dL"]
    print("label (loss on - loss off): mean %.4f, median %.4f, share below 0 (the donor helps): %.3f" % (
        dl.mean(), float(np.median(dl)), float((dl < 0).mean())))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--threads", type=int, default=3)
    p.set_defaults(fn=cmd_rows)
    p = sub.add_parser("check39")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", default="/tmp")
    p.add_argument("--threads", type=int, default=3)
    p.set_defaults(fn=cmd_check39)
    p = sub.add_parser("specs")
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_specs)
    p = sub.add_parser("fd")
    p.add_argument("--rows", required=True)
    p.add_argument("--runs", action="append", required=True, help="NAME=trace.rtr2, one per run")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--threads", type=int, default=3)
    p.set_defaults(fn=cmd_fd)
    p = sub.add_parser("labels")
    p.add_argument("--trace", required=True, help="the B1 trace (the row-on run of the capture's conversations)")
    p.add_argument("--capture", required=True)
    p.add_argument("--on", required=True, help="the row-on short-read logpos run (B2.logpos's path)")
    p.add_argument("--off", required=True, help="the row-off short-read logpos run (B3.logpos's path)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_labels)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())