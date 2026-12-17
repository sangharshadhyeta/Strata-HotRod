#!/usr/bin/env python3
"""Regression-free matching of the 35B student (Qwen4, n_embd 2048) to the QFN teacher (Qwen3.8, n_embd 2560) through the shared
vocabulary: direct-write memory and controls, measured on held-out texts.  No fitting of the head, no gradient steps on the memory.

Points of the two states (fixed by the inputs, see docs/EXPERT-TRAINING.md section 4):
  student R  [n, HC, N]  the residual after the LAST layer (GRADF records, /router/grad1/grad.rtr2), BEFORE the final HC read
                         (output_hc_norm / output_hc_down / output_hc_up) and before output.weight.  h_S := mq, the head's input
                         after the HC read (what output.weight consumes), [n, N].
  teacher R  [n, HC_T, N_T]  the QFN residual after its LAST layer (GRADF, the same point as the student), with QFN's own head
                         (output_hc_* from the QFN GGUF).  Its mq is the QFN head input (after the HC read, before output.weight).

The student head is stage_a.head_forward / head_backward (the engine's HC read, written out and checked in stage_a's tests).
Teacher and student logits are mq_T @ W_T^T and mq_S @ W_S^T over the shared 248,320-token vocabulary (ids equal; checked in the loader's
token check and by the caller).

Direction (per token):  G = grad over mq of KL(p_T || p_S) = (p_S - p_T) @ W_S ;  d_mq = -G ;  d_R = -head_backward(cache, G)
(the pull-back through the student's head and final norm).  The oracle applies R + eta * d_R.

Memory (direct write, no solve): keys = normalised mq of the write rows, values = d_R of the write rows (flattened HC*N).
Read for a query q: cosine similarity to all keys, top-k, softmax(sim / tau) over the top-k, value = sum w_i d_i,
R' = R + eta * value.  (k, tau, eta) chosen on the validation text by KL to the teacher; eta for the oracle on the write set.
Controls: shuffled values (a fixed permutation of the write rows), constant mean value.  Reference only: ridge from mq to d_R.

The two f16 vocabulary caches sit on the device; logits are taken in blocks of 8192 tokens, so [rows, 248320] is never held.
--device cpu|cuda, --chunk rows per pass (default 1024: one whole text).

Usage
  match.py --selftest                       synthetic checks (FD gradient in float64, memory arms run end to end); small, CPU or cuda
  match.py run --student-texts DIR --teacher-texts DIR --student-head F16 --teacher-head F16 --student-gguf GGUF --teacher-gguf GGUF
               [--device cuda] [--chunk 256] --out DIR
    student-texts DIR: text_<seg>.npz with R, tok (the student's own rows, from the GRADF recording)
    teacher-texts DIR: text_<seg>.npz with R [n, HC_T, N_T] (QFN's GRADF residual) and tok: paired, the same rows and tokens
    teacher-gguf: QFN's shard 2 of 4 (output.weight and output_hc_* are there; shard 1 has no tensors)
    student-head / teacher-head: float16 [V, N] output.weight caches (newexp.py cachehead writes the student's)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router_grad"))
import stage_a as sa  # noqa: E402  (head_forward / head_backward / DenseHead / GgufHead)

VB = 8192                       # vocabulary block
ETAS = (0.25, 0.5, 1.0, 2.0)
KS = (16, 128)
TAUS = (0.05, 0.2)
RIDGE = (1e-2, 1.0, 100.0)


class F16Head:
    """Vocabulary from a float16 [V, N] cache, held on the device once (about 1.0 GB student, 1.3 GB teacher in float16; each block is
    converted to float32 when used).  HC tensors come from a GgufHead (student) or None (teacher: takes the post-norm state)."""

    def __init__(self, path: str, n_vocab: int, n_embd: int, device, hc_src=None):
        need = n_vocab * n_embd * 2
        if os.path.getsize(path) != need:
            raise SystemExit("%s holds %d bytes, expected %d" % (path, os.path.getsize(path), need))
        W = np.fromfile(path, dtype=np.float16).reshape(n_vocab, n_embd)
        self.W = torch.as_tensor(W).to(device)
        del W
        self.n_vocab, self.n_embd, self.hc_src = n_vocab, n_embd, hc_src

    def tensors(self, dtype):
        if self.hc_src is None:
            raise SystemExit("this head has no HC tensors (teacher side takes the post-norm state)")
        return self.hc_src.tensors(dtype)

    def vocab_blocks(self, dtype, vb: int = VB):
        for v0 in range(0, self.n_vocab, vb):
            v1 = min(self.n_vocab, v0 + vb)
            yield v0, self.W[v0:v1].to(dtype)


# ------------------------------------------------------------------ the two passes over the vocabulary
def kl_ce(mq: torch.Tensor, z: torch.Tensor, tgt: torch.Tensor, head_s, head_t, dtype, device, need_grad: bool):
    """Per row: KL(p_T || p_S), CE_S and CE_T on tgt, and (if need_grad) G = grad over mq of KL = (p_S - p_T) @ W_S.
    Two passes over the vocabulary blocks of both heads; no [rows, V] matrix."""
    n = mq.shape[0]
    neg = -math.inf
    lseS = torch.full((n,), neg, dtype=dtype, device=device)
    lseT = torch.full((n,), neg, dtype=dtype, device=device)
    tlS = torch.zeros(n, dtype=dtype, device=device)
    tlT = torch.zeros(n, dtype=dtype, device=device)
    blocks = zip(head_s.vocab_blocks(dtype, VB), head_t.vocab_blocks(dtype, VB))
    for (v0, WS), (v0t, WT) in blocks:
        assert v0 == v0t
        WS, WT = WS.to(device), WT.to(device)
        lS = mq @ WS.T
        lT = z @ WT.T
        lseS = torch.logaddexp(lseS, torch.logsumexp(lS, 1))
        lseT = torch.logaddexp(lseT, torch.logsumexp(lT, 1))
        vb = WS.shape[0]
        inb = (tgt >= v0) & (tgt < v0 + vb)
        idx = (tgt - v0).clamp(0, vb - 1)
        tlS = torch.where(inb, lS.gather(1, idx[:, None]).squeeze(1), tlS)
        tlT = torch.where(inb, lT.gather(1, idx[:, None]).squeeze(1), tlT)
    kl = torch.zeros(n, dtype=dtype, device=device)
    G = torch.zeros_like(mq) if need_grad else None
    for (v0, WS), (v0t, WT) in zip(head_s.vocab_blocks(dtype, VB), head_t.vocab_blocks(dtype, VB)):
        WS, WT = WS.to(device), WT.to(device)
        lS = mq @ WS.T - lseS[:, None]
        lT = z @ WT.T - lseT[:, None]
        pS, pT = lS.exp(), lT.exp()
        kl += (pT * (lT - lS)).sum(1)
        if need_grad:
            G += (pS - pT) @ WS
    return dict(kl=kl, ce_s=-tlS + lseS, ce_t=-tlT + lseT, G=G)


def student_state(R: torch.Tensor, head_s, dtype):
    wts = tuple(w.to(R.device) for w in head_s.tensors(dtype))   # the HC tensors beside the rows (cuda runs)
    cache = sa.head_forward(R, None, False, wts)
    return cache, cache["mq"], wts


def direction(R: torch.Tensor, z: torch.Tensor, tgt: torch.Tensor, head_s, head_t, dtype, device, chunk: int):
    """d_R = -grad over R of KL(p_T || p_S) (pulled back through the student head), per row chunk.  Also KL and CE per row."""
    dR, kl, ce_s, ce_t = [], [], [], []
    for a in range(0, R.shape[0], chunk):
        b = min(R.shape[0], a + chunk)
        Rc = R[a:b].to(device, dtype)
        zc = z[a:b].to(device, dtype)
        tc = tgt[a:b].to(device)
        cache, mq, wts = student_state(Rc, head_s, dtype)
        out = kl_ce(mq, zc, tc, head_s, head_t, dtype, device, need_grad=True)
        back = sa.head_backward(cache, out["G"], tuple(w.to(device) for w in wts), R.shape[1])
        dR.append((-back).cpu())
        kl.append(out["kl"].cpu())
        ce_s.append(out["ce_s"].cpu())
        ce_t.append(out["ce_t"].cpu())
    return torch.cat(dR), torch.cat(kl), torch.cat(ce_s), torch.cat(ce_t)


def metrics(R: torch.Tensor, z: torch.Tensor, tgt: torch.Tensor, head_s, head_t, dtype, device, chunk: int):
    kls, ces, cet = [], [], []
    for a in range(0, R.shape[0], chunk):
        b = min(R.shape[0], a + chunk)
        Rc = R[a:b].to(device, dtype)
        zc = z[a:b].to(device, dtype)
        tc = tgt[a:b].to(device)
        _, mq, _ = student_state(Rc, head_s, dtype)
        out = kl_ce(mq, zc, tc, head_s, head_t, dtype, device, need_grad=False)
        kls.append(out["kl"].cpu())
        ces.append(out["ce_s"].cpu())
        cet.append(out["ce_t"].cpu())
    kl, ce_s, ce_t = torch.cat(kls), torch.cat(ces), torch.cat(cet)
    return dict(kl=float(kl.mean()), ce_student=float(ce_s.mean()), ce_teacher=float(ce_t.mean()), n=int(R.shape[0]))


# ------------------------------------------------------------------ the memory
def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def memory_read(q: torch.Tensor, keys: torch.Tensor, vals: torch.Tensor, k: int, tau: float) -> torch.Tensor:
    """Direct-write read: cosine top-k over the write keys, softmax(sim / tau) over those k, weighted sum of the values.
    q [m, N] (unit), keys [w, N] (unit), vals [w, D]: returns [m, D]."""
    out = torch.empty(q.shape[0], vals.shape[1], dtype=vals.dtype)
    for a in range(0, q.shape[0], 512):
        s = q[a:a + 512] @ keys.T
        top, ti = s.topk(min(k, keys.shape[0]), dim=1)
        w = torch.softmax(top / tau, dim=1)
        out[a:a + 512] = (w[:, :, None] * vals[ti]).sum(1)
    return out


def ridge_fit(keys: torch.Tensor, vals: torch.Tensor, lam: float) -> torch.Tensor:
    """Reference only: B = (K^T K + lam I)^-1 K^T V on the write rows (solve; labelled as a reference, not the memory)."""
    G = keys.T @ keys + lam * torch.eye(keys.shape[1], dtype=keys.dtype)
    return torch.linalg.solve(G, keys.T @ vals)


def apply_write(R: torch.Tensor, val_flat: torch.Tensor, eta: float) -> torch.Tensor:
    return R + eta * val_flat.reshape(R.shape)


# ------------------------------------------------------------------ the experiment
def run_fold(texts: dict, test: str, val: str, write: list, head_s, head_t, dtype, device, chunk, seed: int):
    """One leave-one-text-out fold.  texts: seg -> dict(R, z, tgt).  Returns the metrics of every arm on the test text."""
    gen = torch.Generator().manual_seed(seed)
    Rw = torch.cat([texts[s]["R"] for s in write])
    zw = torch.cat([texts[s]["z"] for s in write])
    tw = torch.cat([texts[s]["tgt"] for s in write])
    d_w, _, _, _ = direction(Rw, zw, tw, head_s, head_t, dtype, device, chunk)
    mq_w = torch.cat([student_state(Rw[a:a + chunk].to(device, dtype), head_s, dtype)[1].cpu()
                      for a in range(0, Rw.shape[0], chunk)])
    keys_all = unit(mq_w)
    vals_all = d_w.reshape(d_w.shape[0], -1)

    Rv, zv, tv = texts[val]["R"], texts[val]["z"], texts[val]["tgt"]
    Rt, zt, tt = texts[test]["R"], texts[test]["z"], texts[test]["tgt"]
    mq_v = torch.cat([student_state(Rv[a:a + chunk].to(device, dtype), head_s, dtype)[1].cpu() for a in range(0, Rv.shape[0], chunk)])
    mq_t = torch.cat([student_state(Rt[a:a + chunk].to(device, dtype), head_s, dtype)[1].cpu() for a in range(0, Rt.shape[0], chunk)])
    d_t, _, _, _ = direction(Rt, zt, tt, head_s, head_t, dtype, device, chunk)
    res = {"test": test, "val": val, "write": write, "n_write": int(Rw.shape[0]), "n_test": int(Rt.shape[0]), "arms": {}}

    res["arms"]["plain_student"] = metrics(Rt, zt, tt, head_s, head_t, dtype, device, chunk)
    res["arms"]["plain_teacher_ce"] = float(torch.cat([kl_ce(
        student_state(Rt[a:a + chunk].to(device, dtype), head_s, dtype)[1], zt[a:a + chunk].to(device, dtype),
        tt[a:a + chunk].to(device), head_s, head_t, dtype, device, False)["ce_t"].cpu()
        for a in range(0, Rt.shape[0], chunk)]).mean())

    def val_kl(Rnew):
        return metrics(Rnew, zv, tv, head_s, head_t, dtype, device, chunk)["kl"]

    # oracle: eta on the write set (in-sample, an upper bound), applied per test token with its own direction
    best_eta = min(ETAS, key=lambda e: metrics(apply_write(Rw, d_w.reshape(d_w.shape[0], -1), e), zw, tw, head_s, head_t,
                                               dtype, device, chunk)["kl"])
    res["arms"]["oracle"] = dict(eta=best_eta, **metrics(apply_write(Rt, d_t.reshape(d_t.shape[0], -1), best_eta), zt, tt,
                                                          head_s, head_t, dtype, device, chunk))

    fracs = (0.25, 0.5, 1.0)
    res["fractions"] = {}
    for f in fracs:
        n_use = max(1, int(round(f * keys_all.shape[0])))
        sel = torch.randperm(keys_all.shape[0], generator=gen)[:n_use]
        keys, vals = keys_all[sel], vals_all[sel]
        perm = torch.randperm(vals.shape[0], generator=gen)
        arms = {}
        # memory and shuffled control: (k, tau, eta) on validation
        for name, V in (("memory", vals), ("shuffled", vals[perm])):
            best = None
            for k in KS:
                for tau in TAUS:
                    qv = memory_read(unit(mq_v), keys, V, k, tau)
                    for eta in ETAS:
                        kl = val_kl(apply_write(Rv, qv, eta))
                        if best is None or kl < best[0]:
                            best = (kl, k, tau, eta)
            _, k, tau, eta = best
            qt = memory_read(unit(mq_t), keys, V, k, tau)
            arms[name] = dict(k=k, tau=tau, eta=eta, n_write=n_use,
                              **metrics(apply_write(Rt, qt, eta), zt, tt, head_s, head_t, dtype, device, chunk))
        # constant mean control: eta on validation
        mean_v = vals.mean(0, keepdim=True).expand(Rt.shape[0], -1)
        mean_v_val = vals.mean(0, keepdim=True).expand(Rv.shape[0], -1)
        eta = min(ETAS, key=lambda e: val_kl(apply_write(Rv, mean_v_val, e)))
        arms["constant_mean"] = dict(eta=eta, n_write=n_use,
                                     **metrics(apply_write(Rt, mean_v, eta), zt, tt, head_s, head_t, dtype, device, chunk))
        # reference only: ridge from mq to d (solve)
        best = None
        for lam in RIDGE:
            B = ridge_fit(keys, vals, lam)
            pv = unit(mq_v) @ B
            for eta in ETAS:
                kl = val_kl(apply_write(Rv, pv, eta))
                if best is None or kl < best[0]:
                    best = (kl, lam, eta)
        _, lam, eta = best
        pt = unit(mq_t) @ ridge_fit(keys, vals, lam)
        arms["ridge_reference"] = dict(lam=lam, eta=eta, n_write=n_use,
                                       **metrics(apply_write(Rt, pt, eta), zt, tt, head_s, head_t, dtype, device, chunk))
        res["fractions"][str(f)] = arms
    return res


def load_texts(student_dir: str, teacher_dir: str, tg) -> dict:
    """Scored rows only: row i has the next token tok[i+1], so the last recorded row (no next token) is dropped on both sides.
    The teacher file must carry the same tokens at the same positions (its first n_s - 1 rows are used)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(student_dir, "text_*.npz"))):
        seg = os.path.basename(p)[len("text_"):-len(".npz")]
        q = os.path.join(teacher_dir, "text_%s.npz" % seg)
        if not os.path.exists(q):
            raise SystemExit("no paired teacher file %s: the teacher's last-layer states are not recorded (see docs)" % q)
        s, t = np.load(p), np.load(q)
        tok_s = s["tok"].astype(np.int64)
        m = len(tok_s) - 1                                   # scored rows
        if t["tok"].shape[0] < m or not np.array_equal(tok_s[:m], t["tok"][:m].astype(np.int64)):
            raise SystemExit("%s: teacher rows do not carry the student's tokens at the same positions" % seg)
        R_s = torch.as_tensor(s["R"][:m].astype(np.float32))
        R_t = torch.as_tensor(t["R"][:m].astype(np.float32))
        z = sa.head_forward(R_t, None, False, tg.tensors(torch.float32))["mq"]   # the QFN head input (HC read), [m, N_T]
        out[seg] = dict(R=R_s, z=z, tgt=torch.as_tensor(tok_s[1:m + 1]), scored=m)
    if not out:
        raise SystemExit("no text_*.npz in %s" % student_dir)
    return out


def cmd_run(a):
    device = torch.device(a.device)
    dtype = torch.float32
    os.makedirs(a.out, exist_ok=True)
    gg = sa.GgufHead(a.student_gguf)
    head_s = F16Head(a.student_head, gg.n_vocab, gg.n_embd, device, hc_src=gg)
    tg = sa.GgufHead(a.teacher_gguf)
    head_t = F16Head(a.teacher_head, tg.n_vocab, tg.n_embd, device)
    texts = load_texts(a.student_texts, a.teacher_texts, tg)
    segs = sorted(texts)
    folds = []
    for i, test in enumerate(segs):
        val = segs[(i + 1) % len(segs)]
        write = [s for s in segs if s not in (test, val)]
        r = run_fold(texts, test, val, write, head_s, head_t, dtype, device, a.chunk, seed=1000 + i)
        folds.append(r)
        print("fold %d test=%s done" % (i, test), flush=True)
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(dict(device=str(device), chunk=a.chunk, folds=folds), f, indent=1)
    print("wrote", os.path.join(a.out, "result.json"))


# ------------------------------------------------------------------ self-test (small, synthetic, float64 FD)
def selftest(device: torch.device):
    torch.manual_seed(0)
    HC, N, V, LR, n, NT = 2, 8, 64, 4, 24, 6
    wn = torch.rand(HC * N, dtype=torch.float64) + 0.5
    wd = torch.randn(LR, HC * N, dtype=torch.float64) * 0.3
    wu = torch.randn(HC * N, LR, dtype=torch.float64) * 0.3
    Wo = torch.randn(V, N, dtype=torch.float64) * 0.5
    WoT = torch.randn(V, NT, dtype=torch.float64) * 0.5
    dense_s = sa.DenseHead(wn.numpy(), wd.numpy(), wu.numpy(), Wo.numpy(), HC)
    dense_t = sa.DenseHead(np.zeros(NT), np.zeros((1, NT)), np.zeros((NT, 1)), WoT.numpy(), 1)
    R = torch.randn(n, HC, N, dtype=torch.float64)
    z = torch.randn(n, NT, dtype=torch.float64)
    tgt = torch.randint(0, V, (n,))
    dt = torch.float64

    def kl_of(Rr):
        _, mq, _ = student_state(Rr, dense_s, dt)
        return kl_ce(mq, z, tgt, dense_s, dense_t, dt, torch.device("cpu"), False)["kl"]

    # 1. the pulled-back gradient against central finite differences, float64, a few coordinates
    dR, _, _, _ = direction(R, z, tgt, dense_s, dense_t, dt, torch.device("cpu"), chunk=n)
    worst = 0.0
    for (r, c, j) in [(0, 0, 0), (3, 1, 5), (7, 0, 2), (n - 1, 1, 7), (12, 0, 4)]:
        h = 1e-6
        Rp, Rm = R.clone(), R.clone()
        Rp[r, c, j] += h
        Rm[r, c, j] -= h
        fd = float((kl_of(Rp)[r] - kl_of(Rm)[r]) / (2 * h))
        an = float(-dR[r, c, j])   # dR = -grad, so the gradient of KL is -dR
        worst = max(worst, abs(fd - an) / max(1e-8, abs(fd)))
        print("FD check row %d stream %d col %d: fd %.8f analytic %.8f" % (r, c, j, fd, an))
    print("FD max relative error %.2e (must be < 1e-5)" % worst)
    assert worst < 1e-5, "gradient does not match finite differences"

    # 2. the memory arms run end to end on small synthetic data (write = first 16 rows, read = last 8)
    mq_w = student_state(R[:16], dense_s, dt)[1]
    keys = unit(mq_w)
    vals = dR[:16].reshape(16, -1)
    q = unit(student_state(R[16:], dense_s, dt)[1])
    for k in KS:
        for tau in TAUS:
            out = memory_read(q, keys, vals, k, tau)
            assert out.shape == (8, HC * N) and torch.isfinite(out).all()
    B = ridge_fit(keys, vals, 1.0)
    assert B.shape == (N, HC * N)
    print("memory read and ridge reference run (shapes and finiteness checked)")
    print("selftest OK on", device)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--student-texts", required=True)
    r.add_argument("--teacher-texts", required=True)
    r.add_argument("--student-head", required=True)
    r.add_argument("--teacher-head", required=True)
    r.add_argument("--student-gguf", required=True)
    r.add_argument("--teacher-gguf", required=True)
    r.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    r.add_argument("--chunk", type=int, default=1024)
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.selftest:
        selftest(torch.device("cpu"))
        return 0
    if a.cmd == "run":
        cmd_run(a)
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
