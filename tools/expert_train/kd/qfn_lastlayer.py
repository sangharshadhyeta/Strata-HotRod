#!/usr/bin/env python3
"""QFN teacher, last-layer residual on the five expert-train texts (the teacher side of tools/expert_train/match.py).

Subcommands (called by qfn_lastlayer_rec.sh; NOT run by the author):
  record   --cfg CFG --ids-npz TEXT.npz --trace PATH     one engine start with the GRAD trace on, GEN 1 over the text's token ids
                                                         (the same stdin protocol as kd_data.py record); the raw trace is written.
  extract  --trace PATH --gguf QFN.gguf --student-npz TEXT.npz --out TEXT_OUT.npz [--delete-trace]
                                                         keeps the last layer's R (GRADF) for the first n_s - 1 positions,
                                                         checks the tokens and positions against the student file, deletes the trace.
  check    --trace PATH --gguf QFN_SHARD2 --student-npz TEXT.npz   head on R, CE/top-1 vs the true next tokens (sanity, CPU)
  head     --gguf QFN.gguf --out F16                     output.weight of QFN as float16 [V, n_embd] (newexp.cache_head).

Row count: the engine records one row per prompt token except the last (the 35B's 1000-token prompts gave 999 rows). The text's
999 token ids therefore give 998 rows (positions 0..997), which are exactly the scored rows of the student file (the last student row
has no next token and is dropped by match.py).  extract accepts any record count >= n_s - 1 and keeps the first n_s - 1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "router_grad"))
import stage_a as sa  # noqa: E402


def cmd_record(a):
    import kd_data as kd
    cfg = json.load(open(a.cfg, encoding="utf-8-sig"))
    ids = np.load(a.ids_npz)["tok"].astype(np.int64).tolist()
    trace = os.path.abspath(a.trace)
    if os.path.exists(trace):
        raise SystemExit("%s exists: move it aside first" % trace)
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    env_extra = {"STRATA_ROUTER_TRACE": trace, "STRATA_ROUTER_TRACE_PREFILL": "1", "STRATA_ROUTER_TRACE_PREFILL_EVERY": "1",
                 "STRATA_ROUTER_TRACE_GRAD": "1", "KD_LOG_DIR": os.path.dirname(trace)}
    p, _ = kd.engine_for(a.cfg, env_extra)
    try:
        out, done = kd.gen(p, 1, ids)
    finally:
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(timeout=600)
        except Exception:
            p.kill()
    print("record: %d ids, engine said: %s, trace %d bytes" % (len(ids), done, os.path.getsize(trace)), flush=True)
    return 0


def n_expert_of(gguf: str) -> int:
    import gguf as gg
    r = gg.GGUFReader(gguf)
    t = {x.name: x for x in r.tensors}
    if "blk.0.ffn_gate_inp.weight" not in t:
        raise SystemExit("%s: blk.0.ffn_gate_inp.weight missing" % gguf)
    return int(t["blk.0.ffn_gate_inp.weight"].shape[1])


def cmd_extract(a):
    g = sa.GgufHead(a.gguf)
    n_expert = n_expert_of(a.gguf)
    s = np.load(a.student_npz)
    tok_s = s["tok"].astype(np.int64)
    m = len(tok_s) - 1
    got = {}
    for ch in sa.iter_chunks(a.trace, g.n_embd, g.hc, n_expert):
        got.setdefault(ch.request, ch)
    if len(got) != 1:
        raise SystemExit("%s: %d requests in the trace (want 1); trace kept" % (a.trace, len(got)))
    ch = next(iter(got.values()))
    if ch.n < m:
        raise SystemExit("%s: %d rows, want at least %d; trace kept" % (a.trace, ch.n, m))
    pos = np.asarray(ch.pos)[:m].astype(np.int64)
    tok = np.asarray(ch.tok)[:m].astype(np.int64)
    if not np.array_equal(pos, np.arange(m)) or not np.array_equal(tok, tok_s[:m]):
        raise SystemExit("%s: positions or tokens differ from the student file; trace kept" % a.trace)
    R = np.asarray(ch.R)[:m].astype(np.float32)
    if not np.isfinite(R).all():
        raise SystemExit("%s: non-finite R; trace kept" % a.trace)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, R=R, tok=tok.astype(np.int32), pos=pos.astype(np.int32), request=np.int64(ch.request))
    print("extract: %s rows %d (of %d recorded), R %s, n_embd %d hc %d n_expert %d" % (
        os.path.basename(a.out), m, ch.n, R.shape, g.n_embd, g.hc, n_expert), flush=True)
    if a.delete_trace:
        os.remove(a.trace)
        print("raw trace deleted: %s" % a.trace, flush=True)
    return 0


def cmd_head(a):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # newexp.py is one folder up
    import newexp
    newexp.cache_head(a.gguf, a.out)
    return 0


def cmd_check(a):
    """Head on the recorded R (CPU), CE and top-1 on the true next tokens, for the engine readout (the HC read of layer.cpp:1505-1523
    and the output.weight gemv) and two simpler readouts, as a sanity check that the readout is the one the recording needs.
    No engine pick is on disk for these rows (record.py discards the GEN pick), so this is not an engine-exact check."""
    import torch
    torch.set_num_threads(2)
    g = sa.GgufHead(a.gguf)
    n_expert = n_expert_of(a.gguf)
    s = np.load(a.student_npz)
    tok_s = s["tok"].astype(np.int64)
    m = len(tok_s) - 1
    got = {}
    for ch in sa.iter_chunks(a.trace, g.n_embd, g.hc, n_expert):
        got.setdefault(ch.request, ch)
    if len(got) != 1:
        raise SystemExit("%s: %d requests (want 1)" % (a.trace, len(got)))
    ch = next(iter(got.values()))
    pos = np.asarray(ch.pos)[:m].astype(np.int64)
    if ch.n < m or not np.array_equal(pos, np.arange(m)) or not np.array_equal(np.asarray(ch.tok)[:m].astype(np.int64), tok_s[:m]):
        raise SystemExit("rows do not match the student file")
    R = torch.as_tensor(np.asarray(ch.R)[:m].astype(np.float32))
    tgt = torch.as_tensor(tok_s[1:m + 1])
    wts = g.tensors(torch.float32)
    engine_mq = sa.head_forward(R, None, True, wts)["mq"]
    variants = {"engine_hc_read": engine_mq, "stream0_only": R[:, 0, :].contiguous(), "mean_of_streams": R.mean(1)}
    out = {"rows": m, "n_vocab": g.n_vocab, "n_embd": g.n_embd, "hc": g.hc, "variants": {}}
    for name, mq in variants.items():
        lse = torch.full((m,), -float("inf"))
        tl = torch.zeros(m)
        best = torch.full((m,), -float("inf"))
        arg = torch.zeros(m, dtype=torch.long)
        for v0, Wb in g.vocab_blocks(torch.float32):
            lb = mq @ Wb.T
            lse = torch.logaddexp(lse, torch.logsumexp(lb, 1))
            vb = Wb.shape[0]
            inb = (tgt >= v0) & (tgt < v0 + vb)
            idx = (tgt - v0).clamp(0, vb - 1)
            tl = torch.where(inb, lb.gather(1, idx[:, None]).squeeze(1), tl)
            bv, bi = lb.max(1)
            upd = bv > best
            arg = torch.where(upd, bi + v0, arg)
            best = torch.where(upd, bv, best)
        ce = (lse - tl)
        out["variants"][name] = {"ce_mean": float(ce.mean()), "top1_acc": float((arg == tgt).float().mean()), "rows": m}
        print("%s: CE %.4f nats/token, top-1 %.4f over %d rows" % (name, ce.mean(), (arg == tgt).float().mean(), m), flush=True)
    out["uniform_ce"] = math.log(g.n_vocab)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--cfg", required=True)
    r.add_argument("--ids-npz", required=True)
    r.add_argument("--trace", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--trace", required=True)
    x.add_argument("--gguf", required=True)
    x.add_argument("--student-npz", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--delete-trace", action="store_true")
    k = sub.add_parser("check")
    k.add_argument("--trace", required=True)
    k.add_argument("--gguf", required=True)
    k.add_argument("--student-npz", required=True)
    k.add_argument("--json", default="")
    h = sub.add_parser("head")
    h.add_argument("--gguf", required=True)
    h.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"record": cmd_record, "extract": cmd_extract, "head": cmd_head, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
