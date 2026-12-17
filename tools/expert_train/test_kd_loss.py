"""Unit tests for kd_loss.py: the sparse KL against a dense KL computed independently in numpy float64.

Run: CUDA_VISIBLE_DEVICES= /usr/bin/python3 tools/expert_train/test_kd_loss.py  (or pytest on this file). CPU only, small shapes.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kd_loss as kd  # noqa: E402

M = kd.MissingProbabilityHandling
V, K, T = 50, 6, 3


def _dense_logsoftmax(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def _setup(seed, teacher_mass_outside):
    rng = np.random.default_rng(seed)
    s_logits = rng.normal(size=(1, T, V))
    t_logits = rng.normal(size=(1, T, V)) * 2.0
    ids = np.stack([rng.permutation(V)[:K] for _ in range(T)])[None]   # [1, T, K] distinct top-k ids per position
    tp = np.zeros((1, T, V))
    for t in range(T):
        p = np.exp(_dense_logsoftmax(t_logits[0, t]))
        if not teacher_mass_outside:
            # teacher supported on its top-k only: all other probability removed (renormalised within S)
            mask = np.zeros(V, bool)
            mask[ids[0, t]] = True
            p = np.where(mask, p, 0.0)
            p = p / p.sum()
        tp[0, t] = p
    return s_logits, tp, ids


def _sparse_target(tp, ids):
    return np.log(np.take_along_axis(tp, ids, axis=-1))


def test_zero_full_support_equals_dense_kl():
    s, tp, ids = _setup(0, teacher_mass_outside=False)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    got = kd.sparse_kl_div(torch.tensor(s, dtype=torch.float32), torch.tensor(ids), vals).item()
    want = 0.0
    for t in range(T):
        q = np.exp(_dense_logsoftmax(s[0, t]))
        p = tp[0, t]
        nz = p > 0
        want += float((p[nz] * (np.log(p[nz]) - np.log(q[nz]))).sum())
    assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (got, want)


def test_zero_partial_support_equals_dense_restricted_kl():
    # ZERO: the teacher's top-k is renormalised over S (outside mass taken as zero); the student stays normalised over the full vocabulary
    s, tp, ids = _setup(1, teacher_mass_outside=True)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    got = kd.sparse_kl_div(torch.tensor(s, dtype=torch.float32), torch.tensor(ids), vals).item()
    want = 0.0
    for t in range(T):
        logq = _dense_logsoftmax(s[0, t])
        idx = ids[0, t]
        p = tp[0, t][idx]
        r = p / p.sum()            # ZERO: the teacher is renormalised over its top-k (mass outside is taken as zero)
        want += float((r * (np.log(r) - logq[idx])).sum())
    assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (got, want)


def test_symmetric_uniform_equals_k_plus_one_dense_kl():
    # SYMMETRIC_UNIFORM: outside-S mass is a single tail outcome in teacher and student (the k+1 distribution)
    s, tp, ids = _setup(2, teacher_mass_outside=True)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    got = kd.sparse_kl_div(torch.tensor(s, dtype=torch.float32), torch.tensor(ids), vals,
                           missing=M.SYMMETRIC_UNIFORM).item()
    want = 0.0
    for t in range(T):
        q = np.exp(_dense_logsoftmax(s[0, t]))
        idx = ids[0, t]
        p_s, q_s = tp[0, t][idx], q[idx]
        m_t = 1.0 - p_s.sum()
        m_s = 1.0 - q_s.sum()
        want += float((p_s * (np.log(p_s) - np.log(q_s))).sum() + m_t * (np.log(m_t) - np.log(m_s)))
    assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (got, want)


def test_temperature_zero_renormalises_teacher_on_support():
    # distillation temperature 2, teacher generated at temperature 1: teacher r = p^(1/2) renormalised over S; student dense at 1/2
    s, tp, ids = _setup(3, teacher_mass_outside=True)
    Tmp = 2.0
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    got = kd.sparse_kl_div(torch.tensor(s, dtype=torch.float32), torch.tensor(ids), vals, temperature=Tmp).item()
    want = 0.0
    for t in range(T):
        logq_T = _dense_logsoftmax(s[0, t] / Tmp)
        idx = ids[0, t]
        lp = np.log(tp[0, t][idx]) / Tmp
        r = np.exp(lp - np.log(np.exp(lp).sum()))
        want += float((r * (np.log(r) - logq_T[idx])).sum())
    assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (got, want)


def test_mask_excludes_positions():
    s, tp, ids = _setup(4, teacher_mass_outside=True)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    sl = torch.tensor(s, dtype=torch.float32)
    full = kd.sparse_kl_div(sl, torch.tensor(ids), vals).item()
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    masked = kd.sparse_kl_div(sl, torch.tensor(ids), vals, mask=mask).item()
    only2 = kd.sparse_kl_div(sl[:, :2], torch.tensor(ids[:, :2]), vals[:, :2]).item()
    assert abs(masked - only2) < 1e-5 and masked != full


def test_chunking_is_additive():
    s, tp, ids = _setup(5, teacher_mass_outside=True)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    sl = torch.tensor(s, dtype=torch.float32)
    a = kd.sparse_kl_div(sl, torch.tensor(ids), vals).item()
    b = kd.sparse_kl_div(sl, torch.tensor(ids), vals, chunk_length=1).item()
    assert abs(a - b) < 1e-5


def test_kd_loss_ce_and_kl_terms():
    s, tp, ids = _setup(6, teacher_mass_outside=True)
    labels = np.array([[3, 7, 11]])
    lm = np.array([[1.0, 1.0, 0.0]])
    sl = torch.tensor(s, dtype=torch.float32)
    ce_want = 0.0
    for t in range(2):
        ce_want += -_dense_logsoftmax(s[0, t])[labels[0, t]]
    ce_want /= 2.0
    total0, ce0 = kd.kd_loss(sl, torch.tensor(labels), torch.tensor(lm))
    assert abs(ce0.item() - ce_want) < 1e-5 and abs(total0.item() - ce_want) < 1e-5
    lp = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    total1, ce1 = kd.kd_loss(sl, torch.tensor(labels), torch.tensor(lm), teacher_ids=torch.tensor(ids), teacher_logprobs=lp,
                             kl_weight=0.5)
    kl = kd.sparse_kl_div(sl, torch.tensor(ids), lp, mask=torch.tensor(lm, dtype=torch.float32)).item() / 2.0
    assert abs(ce1.item() - ce_want) < 1e-5
    assert abs(total1.item() - (ce_want + 0.5 * kl)) < 1e-4
    # padded teacher slots (id -1) contribute nothing
    ids_pad = ids.copy()
    ids_pad[..., -1] = -1
    lp_pad = lp.clone()
    lp_pad[..., -1] = -5.0
    total2, _ = kd.kd_loss(sl, torch.tensor(labels), torch.tensor(lm), teacher_ids=torch.tensor(ids_pad),
                           teacher_logprobs=lp_pad, kl_weight=0.5)
    assert torch.isfinite(total2).item()


def test_gradient_flows_to_student_logits():
    s, tp, ids = _setup(7, teacher_mass_outside=True)
    vals = torch.tensor(_sparse_target(tp, ids), dtype=torch.float32)
    sl = torch.tensor(s, dtype=torch.float32, requires_grad=True)
    kd.sparse_kl_div(sl, torch.tensor(ids), vals).backward()
    assert sl.grad is not None and torch.isfinite(sl.grad).all() and sl.grad.abs().sum() > 0


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print("%d passed" % len(fns))
